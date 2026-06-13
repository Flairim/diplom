from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr


def download_era5_t2m(
    years: Iterable[int],
    months: Iterable[int],
    area: tuple[float, float, float, float],
    out_path: str | Path,
    time: str = "12:00",
) -> Path:
    """
    Завантажити поле t2m з ERA5 для заданих років, місяців, регіону.

    Параметри
    ---------
    years : ітерабельне з int
        Список років (наприклад, range(2000, 2024)).
    months : ітерабельне з int
        Список місяців (наприклад, [5, 6, 7, 8, 9]).
    area : (N, W, S, E)
        Межі регіону у градусах. Приклад: (50, -5, 40, 15).
    out_path : str або Path
        Куди зберегти NetCDF.
    time : str
        Час доби UTC, наприклад "12:00". Один зріз на день.

    Повертає
    --------
    Path до збереженого файлу.

    Примітки
    --------
    Потребує cdsapi і налаштованого ~/.cdsapirc (див. README).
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
            "variable": "2m_temperature",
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


def load_dataset(path: str | Path) -> xr.DataArray:
    """
    Завантажити NetCDF та повернути DataArray температури в градусах Цельсія.

    Перетворює:
        - кельвіни → градуси Цельсія;
        - перейменовує координати latitude/longitude → lat/lon (якщо треба);
        - забезпечує сортування часу.
    """
    ds = xr.open_dataset(path)

    for var_name in ["t2m", "2m_temperature", "VAR_2T"]:
        if var_name in ds.data_vars:
            da = ds[var_name]
            break
    else:
        raise ValueError(f"Не знайдено t2m у {path}. Змінні: {list(ds.data_vars)}")

    rename = {}
    if "latitude" in da.coords:
        rename["latitude"] = "lat"
    if "longitude" in da.coords:
        rename["longitude"] = "lon"
    if "valid_time" in da.coords:
        rename["valid_time"] = "time"
    if rename:
        da = da.rename(rename)

    if da.mean().item() > 100:
        da = da - 273.15
    da.attrs["units"] = "degC"
    da.attrs["long_name"] = "2 metre temperature"

    da = da.sortby("time")
    return da


def compute_climatology(
    da: xr.DataArray,
    reference_years: tuple[int, int] = (2000, 2020),
    window_days: int = 15,
) -> xr.DataArray:
    """
    Кліматологічна середня по day-of-year зі згладжуванням ковзним вікном.

    Параметри
    ---------
    da : xr.DataArray
        Поле температури з координатою time.
    reference_years : (start, end) включно.
        Період для обчислення кліматології.
    window_days : int
        Розмір вікна по day-of-year для згладжування.

    Повертає
    --------
    xr.DataArray з координатою dayofyear (1..366).
    """
    start, end = reference_years
    ref = da.sel(time=slice(f"{start}-01-01", f"{end}-12-31"))
    clim = ref.groupby("time.dayofyear").mean("time")
    clim_smooth = (
        clim.pad(dayofyear=window_days, mode="wrap")
        .rolling(dayofyear=window_days, center=True)
        .mean()
        .isel(dayofyear=slice(window_days, -window_days))
    )
    return clim_smooth


def compute_threshold(
    da: xr.DataArray,
    reference_years: tuple[int, int] = (2000, 2020),
    percentile: float = 90.0,
    window_days: int = 15,
) -> xr.DataArray:
    """
    Перцентильний поріг для критерію хвилі тепла (WMO-style).

    Обчислює `percentile`-й перцентиль температури для кожного day-of-year
    у межах ковзного вікна `window_days` навколо нього, на референтному
    періоді.

    Повертає xr.DataArray з координатою dayofyear (1..366) та просторовими
    координатами.
    """
    start, end = reference_years
    ref = da.sel(time=slice(f"{start}-01-01", f"{end}-12-31"))

    doy = ref["time.dayofyear"].values
    half = window_days // 2

    thresholds = []
    days = np.arange(1, 367)
    for d in days:
        diff = np.abs((doy - d + 183) % 366 - 183)  # circular distance in DOY
        mask = diff <= half
        if mask.sum() == 0:
            thresholds.append(np.full(ref.shape[1:], np.nan))
        else:
            window_data = ref.values[mask]
            thresholds.append(np.percentile(window_data, percentile, axis=0))

    result = xr.DataArray(
        np.stack(thresholds, axis=0),
        dims=("dayofyear",) + ref.dims[1:],
        coords={
            "dayofyear": days,
            **{k: ref.coords[k] for k in ref.dims[1:]},
        },
        name=f"t2m_p{int(percentile)}",
    )
    result.attrs["units"] = "degC"
    result.attrs["description"] = (
        f"{percentile}-th percentile of t2m over reference period "
        f"{start}-{end}, smoothed with {window_days}-day window."
    )
    return result


def detect_heatwaves(
    da: xr.DataArray,
    threshold: xr.DataArray,
    min_duration: int = 3,
    spatial_reduction: str = "mean",
) -> pd.DataFrame:
    """
    Виявити хвилі тепла за критерієм:
        T(t) > threshold(dayofyear)  для >= min_duration послідовних днів.

    Параметри
    ---------
    da : xr.DataArray
        Поле температури.
    threshold : xr.DataArray
        Поле порогів з координатою dayofyear.
    min_duration : int
        Мінімальна тривалість хвилі в днях.
    spatial_reduction : "mean" або "any"
        "mean" — порівнюємо просторове середнє температури з просторовим середнім порогу;
        "any" — день вважається перевищеним, якщо в просторі є точка з T > поріг.

    Повертає
    --------
    pd.DataFrame з колонками [start, end, duration, peak_temp, peak_anomaly].
    """
    doy = da["time.dayofyear"]
    thr = threshold.sel(dayofyear=doy)
    anomaly = da - thr

    if spatial_reduction == "mean":
        spatial_dims = [d for d in da.dims if d != "time"]
        series = (anomaly.mean(dim=spatial_dims) > 0).values
    elif spatial_reduction == "any":
        spatial_dims = [d for d in da.dims if d != "time"]
        series = (anomaly > 0).any(dim=spatial_dims).values
    else:
        raise ValueError(f"Unknown spatial_reduction: {spatial_reduction}")

    times = pd.to_datetime(da["time"].values)

    events = []
    i = 0
    n = len(series)
    while i < n:
        if series[i]:
            j = i
            while j < n and series[j]:
                j += 1
            duration = j - i
            if duration >= min_duration:
                window = da.isel(time=slice(i, j))
                spatial_dims = [d for d in da.dims if d != "time"]
                peak_temp = float(window.max().values)
                peak_anom = float(
                    (window - thr.isel(time=slice(i, j))).mean(dim=spatial_dims).max().values
                )
                events.append({
                    "start": times[i],
                    "end": times[j - 1],
                    "duration": duration,
                    "peak_temp": peak_temp,
                    "peak_anomaly": peak_anom,
                })
            i = j
        else:
            i += 1

    return pd.DataFrame(events)


def coarsen_spatial(da: xr.DataArray, factor: int = 4) -> xr.DataArray:
    """
    Просторовий downsampling шляхом усереднення `factor` × `factor` клітин.
    Для ERA5 нативно 0.25°, factor=4 → 1°.
    """
    return da.coarsen(lat=factor, lon=factor, boundary="trim").mean()


def split_time(
    da: xr.DataArray,
    train_range: tuple[str, str],
    val_range: tuple[str, str],
    test_range: tuple[str, str],
) -> dict[str, xr.DataArray]:
    """
    Хронологічний спліт. Без перемішування.
    """
    return {
        "train": da.sel(time=slice(*train_range)),
        "val": da.sel(time=slice(*val_range)),
        "test": da.sel(time=slice(*test_range)),
    }


def summarize(da: xr.DataArray) -> str:
    """Короткий опис DataArray для логування."""
    spatial_dims = [d for d in da.dims if d != "time"]
    return (
        f"{da.name or 't2m'}: "
        f"time={len(da['time'])} "
        f"({pd.to_datetime(da['time'].values[0]).date()} → "
        f"{pd.to_datetime(da['time'].values[-1]).date()}), "
        f"shape={tuple(da.sizes[d] for d in da.dims)}, "
        f"mean={float(da.mean()):.2f} {da.attrs.get('units', '')}"
    )
