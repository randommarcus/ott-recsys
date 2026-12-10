# Reference checks (capstone report)

## How the references were verified

- **Peer-reviewed sources (77).** Every DOI was resolved through the Crossref API on 10 December 2026, and the APA entries
  were generated from the Crossref records (authors, year, title, journal, volume, issue, pages), then corrected by hand
  for sentence case and a few garbled names. 41 of the 77 were published in 2021 or later.
- **Year rule.** ACM papers (DOI prefix 10.1145) use their publication year as ACM itself cites them; other journals use
  the year of the volume. Example: Gomez-Uribe and Hunt (2015), published 28 December 2015 in an issue dated January 2016.
- **Same surname, same year.** Wang (2021) x3 and Wu (2024) x2 are told apart in the text as APA 7 requires
  (initials, or extra co-author names), not with a/b letters.
- **Software documentation and data sources.** Every URL returned HTTP 200 on 10 December 2026. Versions match
  `requirements.lock.txt`.
- **Cross-check.** `python scripts/check_capstone_citations.py` lists citations with no reference entry, and entries never cited.

## Figures taken from industry sources

"Read" = the page was opened during writing and the figure seen on it.

| Reference | Figures used | Status |
|---|---|---|
| FICCI & EY (2026) | M&E ₹2,78,000 crore; digital > ₹1,00,000 crore; 216 million paid video subscriptions in 143 million households; video subscription revenue ₹148 billion (+61%); ~71% bundled | Report PDF too large to open with the tools. Figures read in press coverage (Storyboard18 and Marketing Mind, both 24 March 2026) and an EY summary quoted in search results. **Sudarshan: check the ₹148 billion figure against the PDF if possible.** |
| e4m Staff (2025a), Ormax | 601.2 million users, 41.1%; 10% growth vs 13 to 14%; 148.2 million active paid subscriptions; 129.2 million CTV users, 87% growth; 15,600 respondents, June-July 2025 | Read (exchange4media, 17 Sep 2025; Ormax story page also read) |
| e4m Staff (2025b), ZEE5 | Revenue ₹9,760 million (+6%); EBITDA loss ₹5,480 million vs ₹11,144 million; 1.35 lakh hours, 4,000 films, 1,800 shows, 12 languages | Read |
| Business Standard (2025) | 280 million paying subscribers (May 2025) | Headline read; article body behind a paywall. Date from the article id (27 May 2025). Also reported by Angel One (26 Jun 2025). |
| Gupta (2025) | JioHotstar ~₹9,500 crore FY26 (est.); ZEE5 ~₹1,200 crore FY26; SonyLIV ₹1,100-1,200 crore FY26; Sun NXT ~₹675 crore; most broadcaster OTT loss-making | Read |
| Team Pitch (2025) | Netflix India FY25 ₹3,768.98 crore vs ₹2,845.77 crore; PAT ₹84.80 crore | Read |
| Storyboard18 (2025) | Culver Max FY25 revenue ₹6,151 crore | Read (via fetch tool) |
| XE (2026) | ₹92.77 per US dollar, mid-market, 10 Dec 2026 | Read in search results (XE 92.7703 at 15:10 UTC; Wise ~92.77) |
| Ministry of Law and Justice (2023) | DPDP Act, Act No. 22 of 2023, 11 Aug 2023 | India Code record and PDF located |

Not used because they could not be verified: Prime Video India FY25 revenue (₹4,182 crore, Mint) and JustWatch Q4 2025 market shares.

## Claims about papers

Statements about what each paper found are kept to what the paper's abstract and well-known summaries say. Where we were
unsure of a detail (for example the exact counts in Ferrari Dacrema et al., 2021, or the direction of the effect in Cao
et al., 2024), the text describes the study without the detail.
