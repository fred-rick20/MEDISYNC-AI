# MediSync AI — Design System & Style Reference (`DESIGN.md`)

> **Concept: Clinical Editorial.** Calm, precise, humane. Warm paper surfaces, ink text, one deep teal brand colour, generous whitespace, 1px hairline rules, and data-forward layouts that read like a clear, plain-spoken medical report.
>
> **Audience & Context:** An educational cancer-risk prediction web application (not a medical device) used by patients, students, and the public on phones and laptops, often on slow connections. Every screen must feel trustworthy, legible, and unhurried.

---

## Avoid List (Hard Rules)

Never introduce any of the following into MediSync AI:

- Purple or blue-purple gradients (or multi-hue decorative gradients on backgrounds, headers, or buttons)
- Glassmorphism or `backdrop-filter: blur(...)` cards
- Glowing or neon shadows, or heavy drop shadows
- Gradient text (`background-clip: text`)
- Emoji used as UI icons (use crisp inline SVG icons in `currentColor`)
- Generic stock illustrations or floating background blobs
- Identical `rounded-2xl` cards repeated everywhere
- Centered marketing hero sections with a gradient background and two side-by-side buttons
- Marketing buzzwords such as "revolutionising healthcare", "cutting-edge AI", or "next-gen"
- Any copy, badge, or visual cue that implies the tool diagnoses disease or replaces a doctor

---

## Tokens — Colors

All design tokens live on `:root` (light default) and `[data-theme="dark"]` in `MEDISYNC-AI-main/style.css` using the `--ms-` prefix so the new system coexists cleanly with legacy page styles during migration.

Every foreground/background pairing below has been verified against **WCAG 2.1 AA** (≥ 4.5:1 for normal text, ≥ 3:1 for UI controls and focus rings).

| Token | Role | Light Value | Dark Value | Verified Contrast (Text on Surface / Pair) |
| :--- | :--- | :--- | :--- | :--- |
| `--ms-bg` | Page background (warm paper / deep slate) | `#F5F3EE` | `#101615` | Base canvas |
| `--ms-surface` | Primary card, navbar, panel surface | `#FBFAF7` | `#161D1C` | Elevated 1 step |
| `--ms-surface-2` | Subtle recessed surface (table headers, callouts, inputs) | `#EFECE5` | `#1D2625` | Recessed / subtle fill |
| `--ms-border` | 1px hairline dividers, card & panel borders | `#DAD6CB` | `#2A3533` | Structural hairline |
| `--ms-border-strong` | Stronger decorative dividers & table rules | `#BFB9AA` | `#3B4A47` | Decorative / hover rule |
| `--ms-border-control` | Interactive control borders (inputs, selects, textareas, segmented controls, secondary buttons) | `#888274` | `#627773` | Light: 3.66:1 (surface) / 3.45:1 (bg) / 3.24:1 (surface-2) · Dark: 3.59:1 (surface) / 3.84:1 (bg) / 3.25:1 (surface-2) |
| `--ms-text` | Primary ink text | `#1B2220` | `#E9EEEC` | Light: 14.61:1 (bg) / 15.52:1 (surface) · Dark: 15.60:1 (bg) / 14.60:1 (surface) |
| `--ms-text-muted` | Secondary copy, captions, labels, helper text | `#55605C` | `#9AA7A3` | Light: 5.89:1 (bg) / 6.26:1 (surface) · Dark: 7.35:1 (bg) / 6.87:1 (surface) |
| `--ms-placeholder` | Placeholder text inside inputs, textareas, and chat composer (`opacity: 1`) | `#626E6A` | `#879591` | Light: 5.08:1 (surface) / 4.78:1 (bg) · Dark: 5.49:1 (surface) / 5.87:1 (bg) |
| `--ms-primary` | Deep teal brand colour (primary CTA, links, active state) | `#0E6B63` | `#4DB6AC` | Light: 5.74:1 (bg) / 6.09:1 (surface) · Dark: 7.50:1 (bg) / 7.01:1 (surface) |
| `--ms-primary-hover` | Primary hover / pressed state | `#0A524C` | `#7CCBC3` | Light: 9.04:1 w/ on-primary · Dark: 9.08:1 w/ on-primary |
| `--ms-primary-soft` | Subtle primary tint (active nav pill, highlight) | `#E3F0EE` | `#142E2B` | Soft accent background |
| `--ms-on-primary` | Text & icons on `--ms-primary` buttons | `#FFFFFF` | `#06201D` | Light: 6.36:1 · Dark: 6.98:1 |
| `--ms-focus` | Focus-visible ring colour | `#0E6B63` | `#4DB6AC` | ≥ 5.7:1 against bg & surface |
| `--ms-risk-low` | Low risk / success foreground & icon | `#1F7A3F` | `#6FCF97` | Light: 5.14:1 (surface) / 4.81:1 (tint) · Dark: 9.01:1 (surface) / 8.36:1 (tint) |
| `--ms-risk-low-bg` | Low risk / success tinted surface | `#EBF5EE` | `#13261C` | Soft semantic fill |
| `--ms-risk-moderate` | Moderate risk / warning foreground & icon | `#9A5B00` | `#E6B450` | Light: 5.20:1 (surface) / 4.97:1 (tint) · Dark: 8.97:1 (surface) / 8.34:1 (tint) |
| `--ms-risk-moderate-bg` | Moderate risk / warning tinted surface | `#FDF4E3` | `#292112` | Soft semantic fill |
| `--ms-risk-high` | High risk / error / destructive foreground | `#B3261E` | `#F2877E` | Light: 6.26:1 (surface) / 5.71:1 (tint) · Dark: 6.96:1 (surface) / 6.88:1 (tint) |
| `--ms-risk-high-bg` | High risk / error tinted surface | `#FCECEB` | `#2C1716` | Soft semantic fill |
| `--ms-on-destructive` | Text on solid destructive button | `#FFFFFF` | `#101615` | Light: 6.53:1 · Dark: 7.44:1 |
| `--ms-info` | Informational notice foreground & icon | `#1D5B8C` | `#7CB8E8` | Light: 6.87:1 (surface) / 6.40:1 (tint) · Dark: 8.05:1 (surface) / 7.61:1 (tint) |
| `--ms-info-bg` | Informational notice tinted surface | `#EBF3FA` | `#14222E` | Soft semantic fill |

**Rules:**
- Use `--ms-primary` only for the primary action, links, focus rings, and active navigation state.
- Reserve semantic risk colours (`--ms-risk-low`, `--ms-risk-moderate`, `--ms-risk-high`) strictly for clinical risk outputs, alerts, and validation states — never as decorative accents.
- Never convey meaning by colour alone: always pair colour with an explicit word and an inline SVG icon.

---

## Tokens — Typography

Loaded from Google Fonts with `display=swap` and clean system fallbacks:

- **Display & Headings (`--ms-font-serif`):** `'Newsreader', Georgia, 'Times New Roman', serif` — used for `h1`–`h3`, the navbar/footer `MediSync` wordmark, and large clinical figures (e.g. confidence percentages).
- **Body, Forms, Buttons & Data (`--ms-font-sans`):** `'Public Sans', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif` — used for body prose, navigation, labels, form controls, tables, and buttons.
- **Numeric Data:** Always apply `font-variant-numeric: tabular-nums;` to percentages, scores, dates, and table columns.
- **Reading Measure:** Limit long-form reading text to `--ms-measure: 70ch` (about 65–70 characters per line).

### Fluid Type Scale

| Token / Element | Font Family | Size (`clamp`) | Line Height | Weight | Tracking |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `--ms-text-display` / `h1` | Serif | `clamp(1.875rem, 1.5rem + 1.5vw, 2.75rem)` (30–44px) | `1.15` | `500` | `-0.02em` |
| `--ms-text-h2` / `h2` | Serif | `clamp(1.5rem, 1.3rem + 0.8vw, 2rem)` (24–32px) | `1.22` | `500` | `-0.015em` |
| `--ms-text-h3` / `h3` | Serif | `clamp(1.2rem, 1.1rem + 0.4vw, 1.4rem)` (19–22px) | `1.3` | `500` | `-0.01em` |
| `--ms-text-lead` | Sans | `clamp(1.0625rem, 1rem + 0.25vw, 1.1875rem)` (17–19px) | `1.6` | `400` | `0` |
| `--ms-text-body` / `body` | Sans | `1rem` (16px minimum) | `1.6` | `400` | `0` |
| `--ms-text-sm` | Sans | `0.875rem` (14px) | `1.5` | `400` / `500` | `0` |
| `--ms-text-xs` (eyebrows/meta) | Sans | `0.75rem` (12px) | `1.4` | `600` | `0.06em` (uppercase) |

---

## Tokens — Spacing & Shapes

### 4px Spacing Scale

| Token | Value | Typical Use |
| :--- | :--- | :--- |
| `--ms-space-1` | `4px` | Tight icon-to-label gaps, hairline offsets |
| `--ms-space-2` | `8px` | Inline gaps, badge padding, helper text margin |
| `--ms-space-3` | `12px` | Form label margin, compact control padding |
| `--ms-space-4` | `16px` | Default element gap, mobile container gutter |
| `--ms-space-5` | `20px` | Form group spacing, panel inner spacing |
| `--ms-space-6` | `24px` | Card padding, grid gap |
| `--ms-space-8` | `32px` | Section inner spacing, card header separation |
| `--ms-space-10` | `40px` | Subsection vertical rhythm |
| `--ms-space-12` | `48px` | Section padding (mobile) |
| `--ms-space-16` | `64px` | Section padding (desktop) |

### Radii, Borders & Elevation

- **Control Radius (`--ms-radius-sm`):** `6px` — buttons, inputs, selects, alerts, focus outlines.
- **Card / Panel Radius (`--ms-radius-md`):** `10px` — cards, panels, risk result blocks, tables.
- **Pill Radius (`--ms-radius-pill`):** `9999px` — compact status badges only.
- **Borders:** `1px solid var(--ms-border)` everywhere. Use hairline borders instead of drop shadows to define hierarchy.
- **Shadows:** Almost none. `--ms-shadow-none: none` for cards and panels; `--ms-shadow-subtle: 0 1px 2px rgba(16, 22, 21, 0.06)` only for the sticky navbar or floating dropdown menus when open.

---

## Components

All new components are prefixed with `.ms-` in `MEDISYNC-AI-main/style.css`. Every interactive control has a minimum touch target of `44px` height (and `44px × 44px` for icon-only buttons).

1. **Buttons (`.ms-btn`)**:
   - Variants: `.ms-btn--primary`, `.ms-btn--secondary`, `.ms-btn--quiet`, `.ms-btn--destructive`, plus `.ms-btn--sm` (still ≥ 44px touch area on mobile) and `.ms-btn--icon` (`44px × 44px`).
   - States: `:hover` (solid colour shift, no bounce/lift), `:focus-visible` (`2px solid var(--ms-focus)` with `2px` offset), `:active` (`transform: translateY(1px)`), `:disabled` (`opacity: 0.5; cursor: not-allowed`).
2. **Form Controls (`.ms-input`, `.ms-select`, `.ms-textarea`, `.ms-check`, `.ms-radio`)**:
   - Always paired with a visible `<label class="ms-label" for="...">`, optional `.ms-help` helper text, and `.ms-error-text` (associated via `aria-describedby`, styled with `--ms-risk-high` + warning icon).
   - Grouped inside `.ms-field` and `.ms-fieldset` (with `.ms-legend`).
   - Minimum `44px` height, `16px` font size (prevents iOS Safari auto-zoom), `6px` radius, `1px solid var(--ms-border-control)`, and `::placeholder` styled with `--ms-placeholder` at `opacity: 1`.
3. **Cards & Panels (`.ms-card`, `.ms-panel`)**:
   - `.ms-card`: `--ms-surface` background, `1px solid var(--ms-border)`, `10px` radius, `24px` padding, no drop shadow.
   - `.ms-panel`: `--ms-surface-2` recessed surface for supplementary context or grouped summaries.
4. **Alerts & Notices (`.ms-alert`)**:
   - Variants: `.ms-alert--info`, `.ms-alert--success`, `.ms-alert--warning`, `.ms-alert--error`.
   - Left `3px` accent border + tinted semantic background + inline SVG icon + plain-spoken text. Uses `role="alert"` for errors and `role="status"` for info/success.
5. **Badges (`.ms-badge`)**:
   - Compact inline label (`.ms-badge--neutral`, `.ms-badge--low`, `.ms-badge--moderate`, `.ms-badge--high`, `.ms-badge--info`). Always includes a word (and icon when indicating risk).
6. **Risk Result Panel (`.ms-risk-result`)**:
   - Variants: `.ms-risk-result--low`, `.ms-risk-result--moderate`, `.ms-risk-result--high`.
   - Structure: top status row with **SVG icon + clear risk label** (never colour alone), a large **Newsreader serif confidence figure** (`tabular-nums`), a **plain-language explanation sentence** (max `70ch`), model metadata row, and the embedded **Educational Disclaimer** notice.
7. **Tables (`.ms-table-wrap`, `.ms-table`)**:
   - Horizontally scrollable wrapper on small screens (`overflow-x: auto`). Clean `1px` horizontal hairline rules, `--ms-surface-2` header row, right-aligned numeric columns with `tabular-nums`.
8. **Page Header & Section Header (`.ms-page-header`, `.ms-section-header`)**:
   - Left-aligned editorial hierarchy: optional uppercase eyebrow (`.ms-eyebrow`), Newsreader `h1`/`h2`, optional lead paragraph capped at `70ch`, separated by a bottom `1px` hairline rule.
9. **Empty States & Loading States (`.ms-empty`, `.ms-loading`, `.ms-spinner`, `.ms-skeleton`)**:
   - `.ms-empty`: calm bordered panel explaining what belongs here and offering one clear next action button.
   - `.ms-loading`: inline accessible spinner (`aria-busy="true"`) or static skeleton bar (pulse disabled under `prefers-reduced-motion`).
10. **Educational Disclaimer (`.ms-disclaimer`)**:
    - Standard reusable notice: *"Educational project, not a medical device. Results are not a diagnosis. See a qualified healthcare professional."* Rendered in the shared footer and reusable inside prediction forms and result panels.

---

## Layout

- **Content Width:** `--ms-container-max: 1120px` (`.ms-container`), with fluid horizontal padding `clamp(16px, 4vw, 32px)`.
- **Reading Width:** `.ms-prose` constrained to `70ch`.
- **Breakpoints:**
  - `< 860px`: Mobile navigation collapses into a hamburger button opening a full-width panel.
  - `320px` minimum supported viewport width — zero horizontal scroll at any width from `320px` up.
  - Safe-area insets (`env(safe-area-inset-top)`, `env(safe-area-inset-left)`, `env(safe-area-inset-right)`, `env(safe-area-inset-bottom)`) respected on the sticky navbar and mobile drawer.
- **Z-Index Scale:** `--ms-z-nav: 100`, `--ms-z-dropdown: 200`, `--ms-z-drawer: 300`, `--ms-z-skip: 1000`.

---

## Theming & Motion

- **Theme Attribute:** `data-theme="light"` or `data-theme="dark"` on `<html>`, paired with `color-scheme: light` / `color-scheme: dark`.
- **Default & Persistence:** Defaults to `window.matchMedia('(prefers-color-scheme: dark)')`. User choice is stored in `localStorage` under `ms-theme` (wrapped in `try/catch` for private-browsing safety).
- **Zero Flash of Wrong Theme:** A tiny inline `<script>` in `<head>` sets `document.documentElement.dataset.theme` synchronously before first paint.
- **Theme Toggle:** Accessible `<button>` in the navbar with sun/moon inline SVG icons, `aria-pressed`, and dynamic `aria-label` (`"Switch to dark mode"` / `"Switch to light mode"`).
- **Motion:** Restrained, functional only (`opacity`, `transform`, and short `150ms` colour transitions for theme switching). All transitions and animations are disabled under `@media (prefers-reduced-motion: reduce)`.

---

## Accessibility

- **Skip Link:** `.ms-skip-link` jumps straight to `#main-content` (`<main id="main-content" tabindex="-1">`).
- **Landmarks:** `<header>`, `<nav aria-label="Primary">`, `<main id="main-content">`, `<footer>`.
- **Active Navigation:** Marked with `aria-current="page"`.
- **Focus Visibility:** `2px solid var(--ms-focus)` with `2px` offset on `:focus-visible` across all interactive elements.
- **Control Borders & Placeholders:** Interactive form controls (`.ms-input`, `.ms-select`, `.ms-textarea`, `.ms-chat-input`, `.ms-segmented`) and `.ms-btn--secondary` use `--ms-border-control` (`#888274` light: 3.66:1 on surface / 3.45:1 on bg; `#627773` dark: 3.59:1 on surface / 3.84:1 on bg — WCAG 1.4.11 ≥ 3:1). Input and textarea placeholders use `--ms-placeholder` with `opacity: 1` (`#626E6A` light: 5.08:1 on surface; `#879591` dark: 5.49:1 on surface — WCAG 1.4.3 ≥ 4.5:1).
- **Touch Targets:** Minimum `44px × 44px` on all buttons, links in navigation/drawers, and form controls.
- **Mobile Drawer Keyboard Support:** Full viewport height (`100dvh` with `100vh` fallback, scrollable if taller than the viewport), traps `Tab` / `Shift+Tab` focus while open, closes on `Escape`, backdrop click, or link click, and returns focus to the toggle button.

---

## Do's and Don'ts

- **Do** use `--ms-*` tokens and `.ms-*` classes for all new and migrated UI.
- **Do** keep forms plain-spoken with visible labels, helper text, and clear error recovery.
- **Do** pair every risk status with an SVG icon, a clear word, and a plain-language explanation.
- **Don't** add gradients, glassmorphism, emoji icons, or decorative animations.
- **Don't** link to broken or unimplemented routes (`/settings`, `/reports`, `/support`).
- **Don't** break existing Flask routes, Jinja block names, form `name`/`id` attributes, or JS hooks.

---

## Agent Prompt Guide

Read `DESIGN.md` before changing any UI in MediSync AI. Use the "Clinical Editorial" tokens (`--ms-*`) and `.ms-*` components defined in `MEDISYNC-AI-main/style.css` and the shared layout in `MEDISYNC-AI-main/base.html`. Never reintroduce purple/teal-lime gradients, glassmorphism, emoji icons, or claims that the app diagnoses illness. Keep all copy calm, plain-spoken, and accessible (WCAG AA contrast, 44px targets, keyboard navigable, `prefers-reduced-motion` safe).

---

## Open Questions

1. **Legacy Page Inline Styles:** 14 of 15 page templates define inline `<style>` blocks with hardcoded light backgrounds (`#fff`, `#f8f9fa`), dark text (`#2c3e50`, `#333`), and teal-lime gradients (`#00b09b` → `#96c93d`). They will visually clash in dark mode until migrated one by one in subsequent tasks.
2. **Broken Links in Existing Pages:** `profile.html` links to `/reports` and `/support` (404), and `app.py`'s `/settings` route crashes with `TemplateNotFound: settings.html`. The new navbar omits all three, but `profile.html` still contains those links until it is migrated.
3. **Floating Chat & Feedback Buttons:** Defined inline in `base.html` (`bottom: 32px; right: 32px` and `bottom: 110px; right: 32px`, `z-index: 9999`), they overlap `.floating-result` on `lung-cancer-prediction.html` and `breast-cancer-prediction.html` and the footer on narrow screens. Left untouched in this foundation pass; confirm whether to remove or integrate them in a later pass.
4. **Logo Asset (`MEDISYNC_2.png` / `MEDISYNC 2.jpg`):** `MEDISYNC 2.jpg` has an opaque white background; `MEDISYNC_2.png` has a transparent background but dark navy text (illegible in dark mode) and a misspelled tagline ("SYCHRONVATE"). Using the serif text wordmark `MediSync` solves both; confirm if a clean SVG mark is desired later.
