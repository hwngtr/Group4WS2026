# Midterm slides (Week 8)

Slidev deck for the 15-minute Group 4 midterm presentation, in the Effect design language:
OKLCH zinc surfaces, emerald accent, Inter + JetBrains Mono, hairline tables and `// ` mono
eyebrows. Animations use Slidev's `v-click` reveals; the cover grid is a CSS animation that is
disabled under `prefers-reduced-motion`.

## Build and present

```bash
cd slides/midterm
pnpm install
pnpm dev        # present at http://localhost:3030
pnpm build      # static SPA in dist/
pnpm export     # PDF, needs playwright-chromium
```

Node 22.12 or newer is required by Slidev.

## What must be filled in before presenting

- The **Team and contributions** slide is the required team-membership slide. One row per
  member, each with a role and a concise Weeks 1–7 contribution. Each member presents their
  own row.
- Numbers on the detection and recognition slides come from the Week 1–7 reports in this
  repository. If a run changes, update the deck from the report, not from memory.

## Honesty rules the deck follows

- No character accuracy is claimed for recognition: detector crops have no character labels.
- The 97-box ablation is decoder-behaviour evidence, not a benchmark.
- Every failure shown is a real one from this rebuild.
