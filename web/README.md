# DRISE web demo

The site at [drise.vercel.app](https://drise.vercel.app).

- `public/index.html`: the landing page, a static file on the design kit in `public/assets`.
- `public/drise-app.js`: the live parser on that page (word boxes, fields, line items, checks, JSON).
- `public/samples/`: two synthetic documents and the results the live API returned for them.
- `app/api/parse/route.ts`, `app/api/health/route.ts`: forward to the FastAPI service at `DRISE_API_URL`
  (on Vercel, a private service binding set in `../vercel.json`; locally `http://127.0.0.1:8000`).
- `next.config.ts`: rewrites `/` to `public/index.html`.

```bash
# terminal 1, repo root: the API
PYTHONPATH=src uvicorn api.main:app --port 8000

# terminal 2: the site
npm install && npm run dev
```

Files over 4 MB are refused (Vercel caps a request body at 4.5 MB). `next start` serves only what was in
`public/` at build time, so rebuild after adding a file there.
