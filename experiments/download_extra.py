"""Baixa variáveis climáticas extras da NASA POWER (mesma grade e API das já usadas).

RH2M (umidade relativa a 2 m, %), T2M_MAX e T2M_MIN (°C), diário, 2006 a 2026.
Saída: data/raw/climate_ce/nasa_power_extra_<ano>.json.gz
"""
import gzip
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/climate_ce"
B = "latitude-min=-8&latitude-max=-2.5&longitude-min=-41.5&longitude-max=-37"


def main():
    years = range(int(sys.argv[1]) if len(sys.argv) > 1 else 2006, 2027)
    for y in years:
        f = OUT / f"nasa_power_extra_{y}.json.gz"
        if f.exists():
            continue
        end = f"{y}1231" if y < 2026 else "20261031"
        data = {}
        for par in ["RH2M", "T2M_MAX", "T2M_MIN"]:
            url = (f"https://power.larc.nasa.gov/api/temporal/daily/regional?{B}&parameters={par}"
                   f"&community=AG&start={y}0101&end={end}&format=JSON&time-standard=UTC")
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(url, timeout=300) as r:
                        data[par] = json.load(r)
                    break
                except Exception as e:  # noqa: BLE001
                    print(y, par, "erro", e, flush=True)
                    time.sleep(20 * (attempt + 1))
            else:
                raise SystemExit(f"falhou {y} {par}")
        with gzip.open(f, "wt") as g:
            json.dump(data, g)
        print(y, "ok", flush=True)


if __name__ == "__main__":
    main()
