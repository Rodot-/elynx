# Third-party code shipped with elynx_interactive

The dashboard's pages load nothing from the internet: every JavaScript library is copied here at a fixed version.
To update one: download the new version from the source below, check its checksum, replace the file (keep the
version in the file name), update this table and the `<script>` tag in `static/index.html`, and run the browser
tests (`tests/browser/README.md`) in Chromium and Firefox. One library per pull request.

| Library | Version | File | Licence | Source | Why |
|---|---|---|---|---|---|
| plotly.js (dist-min) | 4.3.1 | `static/vendor/plotly-4.3.1.min.js` | MIT (`static/vendor/plotly-LICENSE.txt`) | npm `plotly.js-dist-min` 4.3.1, sha512 `l+I30mRR6RGc531WCrXHl2E8K17lVvsWBQFkYzz870FudpGLY3g3W/fgU97fP1Pt2fZXAV90miV56AvMufA9Eg==` | All plots: WebGL scatter, lines, images, hover, box/lasso selection, PNG/SVG export |

Checked for updates: 2026-12-20. Check again monthly or with each elynx release.
