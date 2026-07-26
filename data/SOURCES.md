# Data Sources

## Primary Dataset: Beijing PM2.5 Air Quality Data (UCI Repository)

**Source URL:** https://archive.ics.uci.edu/ml/machine-learning-databases/00381/PRSA_data_2010.1.1-2014.12.31.csv  
**Retrieved:** 2026-07-27  
**License:** UCI Repository citation request (academic/non-commercial use permitted)  
**Citation:** Liang X, Zou T, Guo B, Li S, Zhang H, Zhang S, Huang H, Chen SX. "Assessing Beijing's PM2.5 pollution: severity, weather impact, APEC and winter heating." Proceedings of the Royal Society A. 2015.

**Description:** Hourly PM2.5 concentration and meteorological data from the US Embassy in Beijing, 2010-01-01 to 2014-12-31. ~43,824 hourly records.

**Columns:**
- `No` — Row index
- `year`, `month`, `day`, `hour` — Timestamp components
- `pm2.5` — PM2.5 concentration (µg/m³) — **TARGET**
- `DEWP` — Dew point (°C)
- `TEMP` — Temperature (°C)
- `PRES` — Pressure (hPa)
- `cbwd` — Combined wind direction (categorical: NW, NE, SE, SW, cv)
- `Iws` — Cumulative wind speed (m/s)
- `Is` — Cumulative hours of snow
- `Ir` — Cumulative hours of rain
