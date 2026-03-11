# RAZ Toolkit

A Python command-line tool that automates data collection from the [Kids A-Z / Reading A-Z](https://www.kidsa-z.com) platform, enabling classroom teachers to generate actionable reading progress reports without manual navigation.

## Motivation

The Reading A-Z web interface requires teachers to click through several menus to check each student's weekly activity or skills accuracy. For a class of 25+ students this quickly becomes tedious. This toolkit automates those workflows with Selenium, exports clean CSV and PDF reports, and applies a chi-square goodness-of-fit test to quantify how closely each student's activity matches the intended reading cycle (Listen → Read → Quiz → Practice Recording).

## Features

| Report | Description | Output |
|---|---|---|
| **Class Accuracy** (`C`) | Scrapes each student's skills accuracy over the last 30 days and computes a weighted average correct/total ratio | Dated `.csv` |
| **Weekly Readers** (`W`) | Pulls the last 7 days of class activity and flags whether each student met the 2-hour time goal and 3-recording goal | Dated `.csv` |
| **Individual Student** (`I`) | Generates a per-student bar chart of reading cycle quality (chi-square p-values) and a table of recent books | Dated `.pdf` |

## Technical Approach

- **Web scraping** — Selenium WebDriver drives a Chrome session to authenticate and navigate the Kids A-Z dynamic (Angular) pages. BeautifulSoup parses the rendered HTML for table extraction.
- **Data processing** — pandas DataFrames clean and reshape the raw activity logs, separating leveled readers from decodable phonics titles.
- **Statistical analysis** — `scipy.stats.chi2_contingency` computes a chi-square statistic comparing each student's observed reading cycle steps against an ideal 1:1:3:1 (Listen:Read:Quiz:Recording) distribution. The resulting p-values serve as an interpretable "reading cycle quality" score.
- **Report generation** — matplotlib produces bar and line charts; FPDF assembles them alongside data tables into a printable PDF.

## Dependencies

Install all dependencies with:

```bash
pip install selenium beautifulsoup4 pandas scipy matplotlib numpy fpdf2
```

You will also need a compatible [ChromeDriver](https://chromedriver.chromium.org/downloads) on your `PATH` that matches your installed version of Google Chrome.

## Usage

Run the toolkit from the command line:

```bash
python RAZ_toolkit.py
```

You will be prompted for your Reading A-Z username and password, then presented with three options:

```
'C' — Class skills accuracy report (last 30 days)
'W' — Weekly reading time and recording check
'I' — Individual student reading cycle PDF report
```

Reports are written to the **parent directory** of the script.

### Class Accuracy Report (`C`)

Visits each student's skills page and computes their weighted accuracy (correct answers / total questions) across all skills attempted in the last 30 days. Output columns:

| Name | \<today's date\> |
|---|---|
| Student Name | 0.84 |

### Weekly Readers Report (`W`)

Checks whether each student met the weekly goals:

- **Time Completed** — at least 2 hours of total interaction
- **Recording Completed** — at least 3 practice recordings
- **Time Debt** — remaining time needed to reach the 2-hour goal

Also prints the students who met the time goal and the top 5 by session time.

### Individual Student Report (`I`)

After printing the class roster, you select one or more students by index number. For each selected student the tool generates **two pages** in the PDF:

**Page 1 — Recent Performance**
1. Scrapes all available activity history
2. Filters to Listen, Read, Quiz, and Practice Recording events
3. Separates leveled reader books from decodable phonics readers
4. Computes a per-book chi-square p-value against the ideal reading cycle ratio
5. Bar chart of the 5 most recent books by reading cycle quality
6. Summary table of the 5 most recent leveled reader titles

**Page 2 — Reading History**
1. Line chart showing reading cycle quality trend over all recorded books
2. (If applicable) Decodable reader section with a cycle-count table image and a data table of the 5 most recent decodable titles

## Project Structure

```
RAZ_toolkit/
└── RAZ_toolkit.py   # All source code
    ├── Driver        # Selenium session management and page scraping
    ├── DataHandler   # Data cleaning and title summarization
    ├── Plots         # Chi-square analysis and matplotlib chart generation
    ├── ReportPDF     # FPDF subclass for PDF report assembly
    └── program()     # CLI entry point
```

## Notes

- The Kids A-Z site uses Angular and dynamically updates tables; Selenium explicit waits are used throughout to handle load timing.
- The decodable title list (`DECODABLE_TITLES`) covers the phonics readers used in a specific curriculum. Update this list to match your school's materials.
- ChromeDriver is launched in a visible window so that you can intervene if the site presents an unexpected prompt (e.g., a multi-factor authentication challenge).
