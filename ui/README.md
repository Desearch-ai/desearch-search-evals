# Results page

Shows the scores, costs and answers of every search provider. It reads the JSON files in
`public/data/` and makes no API calls.

You need Node.js 22.13 or newer.

```bash
cd ui
npm ci
npm run dev
```

To show your own results, run this in the repository root and reload the page:

```bash
uv run search-evals --report --page ui/public/data
```

Use the same `--limit` or `--all` as in your run. The page shows the questions every provider has an
answer for. BrowseComp gets scores only, because its authors ask that its questions and answers never
appear online.

Before a pull request:

```bash
npm run lint
npm run build
```

The fonts are Schibsted Grotesk and Geist Mono. Their licenses are in `public/fonts/`.
