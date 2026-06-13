from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import xarray as xr


WIND_VARS = {
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
}
FLUX_VARS = {
    "ssr": "surface_net_solar_radiation",
    "str": "surface_net_thermal_radiation",
}


def download_era5_fields(
    years: Iterable[int],
    months: Iterable[int],
    area: tuple[float, float, float, float],
    out_path: str | Path,
    variables: Sequence[str],
    time: str = "12:00",
) -> Path:
    """
    Завантажити довільний набір single-level змінних ERA5 (вітер, потоки тощо).

    variables : повні назви ERA5, напр.
        ["10m_u_component_of_wind", "10m_v_component_of_wind",
         "surface_net_solar_radiation", "surface_net_thermal_radiation"].
    Решта параметрів — як у data_utils.download_era5_t2m.
    """
    import cdsapi

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[skip] {out_path} вже існує")
        return out_path

    client = cdsapi.Client()
    client.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": list(variables),
            "year": [str(y) for y in years],
            "month": [f"{m:02d}" for m in months],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": time,
            "area": list(area),
            "format": "netcdf",
        },
        str(out_path),
    )
    return out_path


def _rename_coords(da: xr.DataArray) -> xr.DataArray:
    rename = {}
    if "latitude" in da.coords:
        rename["latitude"] = "lat"
    if "longitude" in da.coords:
        rename["longitude"] = "lon"
    if "valid_time" in da.coords:
        rename["valid_time"] = "time"
    return da.rename(rename) if rename else da


def _open_nc_or_zip(path: Path) -> xr.Dataset:
    """
    Відкрити NetCDF або ZIP-архів (новий формат CDS API >= 0.7).

    Новий CDS API повертає ZIP із кількома .nc файлами (наприклад,
    instant-step і accum-step). Об'єднуємо всі NetCDF у єдиний Dataset.
    """
    import zipfile

    path = Path(path)
    if zipfile.is_zipfile(path):
        import tempfile, os
        with zipfile.ZipFile(path) as zf:
            nc_names = [n for n in zf.namelist() if n.endswith(".nc")]
            if not nc_names:
                raise ValueError(f"ZIP {path} не містить .nc файлів: {zf.namelist()}")
            tmpdir = tempfile.mkdtemp(prefix="era5_uvq_")
            datasets = []
            for name in nc_names:
                extracted = zf.extract(name, tmpdir)
                try:
                    ds = xr.open_dataset(extracted, engine="netcdf4")
                    datasets.append(ds)
                except Exception:
                    ds = xr.open_dataset(extracted, engine="scipy")
                    datasets.append(ds)
            if len(datasets) == 1:
                return datasets[0]
            # Об'єднуємо: беремо union змінних (merge)
            return xr.merge(datasets, compat="override")
    else:
        try:
            return xr.open_dataset(path, engine="netcdf4")
        except Exception:
            return xr.open_dataset(path, engine="scipy")


def load_uvq(
    path: str | Path,
    coarsen_factor: int = 4,
    build_q: bool = True,
) -> dict[str, xr.DataArray]:
    """
    Завантажити вітер (u, v) і (опційно) скласти джерело Q з потоків.

    Параметри
    ---------
    path : NetCDF або ZIP-архів (новий формат CDS API) із полями вітру/потоків.
    coarsen_factor : просторовий downsampling (4 → з 0.25° у 1°), як coarsen_spatial.
    build_q : якщо True і у файлі є ssr/str, повертає Q = ssr + str (чиста радіація).

    Повертає dict із ключами 'u', 'v' та (за наявності) 'q' — xr.DataArray
    на тій самій сітці, що й температура. Нормалізацію (z-score) робіть тим
    самим train_std/clim-пайплайном, що й для температури.
    """
    ds = _open_nc_or_zip(Path(path))
    ds = _rename_coords(ds.rename({}))
    out: dict[str, xr.DataArray] = {}

    def get(name_options):
        for nm in name_options:
            if nm in ds.data_vars:
                return _rename_coords(ds[nm])
        return None

    u = get(["u10", "10m_u_component_of_wind", "VAR_10U"])
    v = get(["v10", "10m_v_component_of_wind", "VAR_10V"])
    if u is None or v is None:
        raise ValueError(f"Не знайдено вітру у {path}. Змінні: {list(ds.data_vars)}")

    if coarsen_factor > 1:
        u = u.coarsen(lat=coarsen_factor, lon=coarsen_factor, boundary="trim").mean()
        v = v.coarsen(lat=coarsen_factor, lon=coarsen_factor, boundary="trim").mean()
    out["u"] = u.sortby("time")
    out["v"] = v.sortby("time")

    if build_q:
        ssr = get(["ssr", "surface_net_solar_radiation"])
        strr = get(["str", "surface_net_thermal_radiation"])
        if ssr is not None and strr is not None:
            q = ssr + strr                                # чиста радіація, J m⁻²
            if coarsen_factor > 1:
                q = q.coarsen(lat=coarsen_factor, lon=coarsen_factor, boundary="trim").mean()
            out["q"] = q.sortby("time")
    return out


def wind_to_grid_units(u_ms: xr.DataArray, lat_deg: np.ndarray,
                       deg_per_cell: float = 1.0, seconds_per_day: float = 86400.0,
                       km_per_deg: float = 111.0) -> xr.DataArray:
    """
    Перевести зональний вітер з м/с у клітини сітки за добу (для адвективного члена).

    Для меридіонального використати без cos(lat). Для зонального ділити на cos(lat),
    бо довготні клітини коротші. Δx_клітини = deg_per_cell·km_per_deg·1000 м.
    """
    dx_m = deg_per_cell * km_per_deg * 1000.0
    factor = seconds_per_day / dx_m
    return u_ms * factor


def standardize_like(field: xr.DataArray, mean: xr.DataArray, std: float) -> xr.DataArray:
    """z-score поля тим самим (mean, std), що використано для температурних аномалій."""
    return (field - mean) / std
