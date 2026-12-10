# 0122 The page says only what the owner set: limits, the day's turn, the contact (M7-D4)

- **Choice (the owner's, 2026-12-10):** (1) no text states a limit in fixed words: the page writes them from numbers,
  its defaults (held equal to the server's by a test) until the answer to its POST names those in force (`limits`).
  (2) The day's cap and the quota get the owner's two sentences, with the next 00:00 UTC in the visitor's time and
  zone. (3) The owner's contact, a mailto link, shows on every `closed`, on the unsupported browser, on a failed microphone check and on `ended`
  for any reason but `end`, `cancelled`, `deadline`, `silence`; `app.js` has the address in parts only. No phone.
- **Reason:** set by the owner on 2026-12-10. Left: a month's cap answers `budget` too, and its text names a day.
- **Undo:** write the numbers back into `index.html` and drop `limits` from `Admission.__call__`; drop `contact`,
  `CONTACT` and the line `id="contact"`.
