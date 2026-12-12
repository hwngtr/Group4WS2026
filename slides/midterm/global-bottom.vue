<template>
  <footer v-if="$slidev.nav.currentPage > 1 && $slidev.nav.currentPage < $slidev.nav.total" class="deck-meta">
    <span>Group 4 · Confidence-Weighted Nôm OCR</span>
    <span>{{ $slidev.nav.currentPage }} / {{ $slidev.nav.total }}</span>
  </footer>
</template>

<style scoped>
.deck-meta {
  position: absolute;
  left: 3.4rem;
  right: 3.4rem;
  bottom: 0.8rem;
  display: flex;
  justify-content: space-between;
  border-top: 1px solid var(--border);
  padding-top: 0.35rem;
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 0.5rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  pointer-events: none;
}
</style>
