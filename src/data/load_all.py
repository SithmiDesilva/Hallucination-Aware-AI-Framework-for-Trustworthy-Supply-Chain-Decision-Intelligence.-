"""One command to build both processed datasets:  python -m src.data.load_all

Purpose in the research: Convenience entry point that builds the processed M5 and DataCo tables in one
  command. It is the first step of the whole pipeline.
"""
from src.data.load_dataco import build_dataco
from src.data.load_m5 import build_m5

if __name__ == "__main__":
    m5 = build_m5()
    print(f"M5: {len(m5):,} long rows")
    dc = build_dataco()
    print(f"DataCo: {len(dc):,} orders")
