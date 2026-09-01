

Readme · MD
# IPO Data-Collection Pipeline
Collects an IPO dataset for US-exchange (NYSE/Nasdaq) listings, 2015–2025, in two cohorts:
- **Cohort A — Domestic (S-1 filers):** seeded from the Jay Ritter founding-age
  workbook `IPO-age.xlsx` (sheet `1975-2025`, ADR code `1` = domestic).
- **Cohort B — Foreign (F-1 filers):** *discovered* by enumerating every F-1 /
  F-1/A in the EDGAR quarterly `form.idx` files (2015–2025) and deduping to the
  earliest F-1 per issuer (CIK).
Every issuer is collapsed into one row with filing economics (offer price,
filing price range, proceeds, shares, overhang, market cap), market data
(first-day close, S&P 500 pre-IPO controls), and the derived metrics
(underpricing, price revision).
## Install & run
This machine has two Pythons; use the CPython that carries the deps:
```powershell
$py = "C:\Users\pc\AppData\Local\Programs\Python\Python311\python.exe"
& $py -m pip install -r ipo_pipeline\requirements.txt   # yfinance, lxml, etc.
# from the Dissertation folder:
& $py -m ipo_pipeline.run sample              # 20-row test (10 dom + 10 for)
& $py -m ipo_pipeline.run discover            # build full Cohort B F-1 list
& $py -m ipo_pipeline.run full --cohort A     # full domestic run
& $py -m ipo_pipeline.run full --cohort B     # full foreign run
& $py -m ipo_pipeline.run full --cohort AB    # everything
```
Runs are **incremental**: each finished row is appended to the output CSV and
skipped on re-run, so the job can be stopped/resumed. Raw filings are cached to
disk, so re-runs do no network I/O for already-seen documents.
## Text scraping & running tests
### How the text scraping works
Every number in the dataset is read out of an SEC filing. The path from EDGAR to
a CSV cell:
1. **Find the filings.** `edgar.py` resolves each issuer to a CIK (Cohort A:
   ticker/name lookup, falling back to EDGAR full-text search; Cohort B: the CIK
   comes straight from `form.idx`), then reads the issuer's filing index to pick
   out the initial S-1/F-1, its amendments and the final 424B prospectus.
2. **Fetch through the cache.** All requests go through one client that enforces
   the SEC rate limit and sends the contact email from `config.py` in the
   `User-Agent`. Every response lands in `cache/http/` (form indexes in
   `cache/form_index/`), so re-runs and re-parses only touch the network for
   documents never seen before. Delete a cached file to force a re-fetch.
3. **HTML to text.** The prospectus is parsed with `lxml`; tags, scripts and
   styles are stripped and whitespace collapsed. Only the **cover page** is
   scanned for economics: that is where price, range, shares and proceeds are
   stated, and it keeps the patterns away from the boilerplate further in.
4. **Pull the fields.** `parsing.py` runs regex patterns over the cover text and
   records `OK` / `FAIL` / `NA` per field in `status_flags`. A pattern that does
   not match yields `FAIL` rather than a guess, so every blank cell is traceable.
| Field | Read from | What it matches |
|---|---|---|
| `offer_price`, `price_unit` | 424B cover | "$X.XX per share / per ADS / per Unit" |
| `range_low`, `range_high` | initial S-1/F-1 cover | "between $X and $Y"; if the cover still shows `$___`, S-1/A / F-1/A amendments are walked in date order until a real range appears |
| `shares_offered`, `shares_outstanding_post` | 424B cover | the offering-size sentence and the "shares outstanding after this offering" line |
| `gross_proceeds` | 424B cover, else computed | `offer_price × shares_offered` when the cover omits it (`gross_proceeds_basis`) |
| `ticker` | cover | "under the symbol XXXX", used when SEC metadata carries no ticker |
| `is_spac`, `is_unit`, `is_ads` / `ads_ratio` | prospectus text | "blank check" / "trust account" / "initial business combination"; per-Unit pricing; "each ADS represents N ordinary shares" |
 
Number strings are normalised in `utils.py` (commas, `million` / `billion`
suffixes) before any arithmetic in `assemble.py`.
### Running the tests
Testing is end-to-end: run a small slice, then score it.
```powershell
# 1. Smoke test: 20 issuers (10 domestic + 10 foreign) -> output/ipo_dataset_sample.csv
& $py -m ipo_pipeline.run sample
 
# 2. Accuracy scorecard: random draw of n issuers, per-field fill rates + CLEAN line
& $py -m ipo_pipeline.validate --seed 7 --n 10
& $py -m ipo_pipeline.validate --seed 42 --n 25    # different draw
```
What to look at:
- The sample run finishes with no traceback; the day's log in `logs/` shows each
  issuer's outcome.
- `offer_price` on the CLEAN line should sit in the 77–100% band quoted under
  *Validated accuracy* below. A lower `first_day_close` rate is expected (SPACs,
  delisted tickers) and is not a parser problem.
- Sort the sample CSV by `n_failures` and read `status_flags` / `notes` for the
  worst rows. For a parse `FAIL`, open the cached HTML in `cache/http/`, confirm
  the value really is on the cover, then extend the matching pattern in
  `parsing.py`.
Re-running after a parser fix: the writer is incremental, so rows already in the
CSV are skipped. Delete those rows (or the whole `output/ipo_dataset_sample.csv`)
and run again. Fetches are served from cache, so a re-parse of the full sample
takes seconds rather than minutes.
## Outputs (`ipo_data/`)
| Path | Contents |
|---|---|
| `output/ipo_dataset.csv` | full run, one row per issuer |
| `output/ipo_dataset_sample.csv` | 20-row sample |
| `output/cohort_b_f1_discovery.csv` | every deduped F-1 issuer found on EDGAR |
| `cache/http/`, `cache/form_index/` | raw filing HTML / JSON / form.idx |
| `cache/prices/` | cached yfinance series (incl. ^GSPC) |
| `logs/` | per-day run log |
## Key columns & formulas
- `offer_price` — final price from the **424B** prospectus cover; `price_unit`
  is `per share` or `per ADS`.
- `range_low` / `range_high` — from the **initial S-1/F-1**; if the initial
  filing carried a `$___` placeholder, the pipeline walks amendments (S-1/A,
  F-1/A) until the range appears and notes that in `status_flags`.
- `range_mid = (low + high) / 2`
- `gross_proceeds` — parsed from the cover; if absent, **computed** as
  `offer_price × shares_offered` (see `gross_proceeds_basis`).
- `overhang = (shares_outstanding_post − shares_offered) / shares_offered`
- `market_cap_offer = offer_price × shares_outstanding_post`
- `underpricing = (first_day_close − offer_price) / offer_price`
- `price_revision = (offer_price − range_mid) / range_mid`
- `sp500_pre15_return` — total ^GSPC return over the 15 trading days before the IPO.
- `sp500_pre30_vol` — std of daily ^GSPC log returns over the 30 trading days
  before the IPO, annualised by √252.
## Security-type flags
- `is_spac` — blank-check / SPAC (detected from the prospectus: "blank check",
  "trust account", "initial business combination").
- `is_unit` — unit offering (share + warrant), priced **per Unit**.
- `security_type` — `ordinary/common` | `ADS` | `unit`.
- SPACs and units are **kept and flagged**, not dropped, so you can include or
  exclude them in analysis. They are conventionally excluded from underpricing
  studies (they price at $10 by construction, ~0 underpricing).
## Validated accuracy (8 random samples, ~160 issuers)
`offer_price` resolves for **77–100%** of completed IPOs (Cohort B often 100%);
`shares_offered`/`shares_outstanding`/`range` are typically 60–90%. The ceiling
on `first_day_close` (≈30–85% depending on the draw) is **not** a parser
limitation — it is (a) SPACs and (b) yfinance purging price history for
acquired/delisted tickers. Re-run any fresh sample yourself:
```powershell
& $py -m ipo_pipeline.validate --seed 7 --n 10
```
The scorecard reports per-field fill rates plus a CLEAN line (operating-company
IPOs only) which is the population you would actually analyse.
## Delisted tickers & the CRSP merge
yfinance returns nothing for tickers Yahoo has purged (companies acquired or
delisted over 2015–2025 — e.g. Radius Health, Intersect ENT, Shockwave→J&J).
For those rows `first_day_close` is blank and flagged, but **the ticker is still
populated** (from SEC files or parsed from the prospectus cover, e.g. "under the
symbol CYBR"). Merge first-day prices for the flagged rows via the Ritter file's
`CRSP Perm` identifier.
## Robustness / audit columns
- `in_scope` — `True` if the **IPO date falls in the study window**
  (2015–2025). The IPO date is the **424B (pricing) date**, not the F-1 filing
  date, so a foreign issuer that filed its F-1 in 2024 but priced in 2025 is
  dated and scoped correctly. Discovery scans F-1s from one year before the
  window to catch issuers whose F-1 predates their in-window IPO. Filter
  `in_scope == True` for the analysis set; `None` = no 424B (never IPO'd).
- `status_flags` — `field=OK|FAIL|NA` for every field, so you can target manual
  cleanup. `n_failures` = count of FAILs (sort by this).
- `notes` — free-text warnings: how the CIK was resolved, range-from-amendment,
  computed-proceeds, **ADS ratio + per-ADS unit**, delisted/recycled ticker,
  unit-mismatch and close-far-from-offer sanity checks.
- `is_ads` / `ads_ratio` — foreign issuers offer **ADSs**; the offer price is
  per ADS and is **not** silently mixed with per-ordinary-share figures. Where
  the prospectus states the ratio (e.g. 1 ADS = 12 ordinary shares) it is
  recorded and flagged.
## Known caveats (by design — flagged, not silently wrong)
- **Recycled/renamed tickers:** Yahoo reuses delisted tickers; a wrong
  first-day close (e.g. far from offer) is flagged in `notes`, not trusted.
- **Delisted foreign issuers:** yfinance fails → row kept with `first_day_close`
  FAIL and a "delisted/renamed" note, never dropped.
- **ADS share counts:** "shares outstanding after the offering" may be quoted in
  ordinary shares while the offer is in ADSs; such rows carry a verify note and
  overhang is skipped on a detected unit mismatch.
- **SPACs / closed-end funds** in the Ritter list parse but their economics
  (e.g. trust-based pricing) differ from operating-company IPOs.
- EDGAR full-text search (the name→CIK fallback) covers 2001+, which spans the
  study window.
## Module map
| File | Role |
|---|---|
| `config.py` | paths, study window, rate limit, contact email |
| `utils.py` | UTF-8 setup, logging, `Status` tracker, number parsing |
| `edgar.py` | rate-limited + disk-cached EDGAR client, resolvers, form.idx |
| `parsing.py` | cover-page extraction (price/range/proceeds/shares/ADS) |
| `market.py` | yfinance first-day close + S&P controls |
| `discovery.py` | Cohort B F-1 enumeration from form.idx |
| `cohorts.py` | Cohort A (Ritter) + Cohort B seed builders |
| `assemble.py` | per-issuer row assembly + derived metrics |
| `run.py` | CLI, incremental writer, progress logging |
 

