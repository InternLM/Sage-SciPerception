# Sage-SciPerception homepage

Source of the Sage-SciPerception website. The code lives on the [`main`](https://github.com/InternLM/Sage-SciPerception) branch.

The site is built with [Hugo](https://gohugo.io/) and the [OINK](https://github.com/pgsty/oink) theme.

## Preview locally

Requires Hugo 0.170+ and Go.

```bash
hugo server
```

Open `http://localhost:1313/Sage-SciPerception/`.

## Edit content

- Pages are in `content/`. Each page has an English file `name.md` and a Chinese file `name.zh.md`.
- Home page sections are in `data/home/en.yaml` and `data/home/zh.yaml`.
- Images and GIFs are referenced from the `main` branch `assets/` directory.

A push to this branch builds and publishes the site.
