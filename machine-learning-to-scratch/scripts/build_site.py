"""Build the HTML pages in ``docs/`` from the reports. Run the studies first."""

from mllab.site.build import build

if __name__ == "__main__":
    for page in build():
        print(f"Wrote {page}")
