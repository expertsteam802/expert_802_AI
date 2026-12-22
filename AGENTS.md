<!-- EXPERTSTEAM MANAGED CLI RULES: START -->
## ExpertsTeam DevStudio environment (managed; keep this section current)
- Product builder: ExpertsTeam DevStudio. Public creator credit: Created by ExpertsTeam, ChrisExpert.
- Detected framework/dependencies: Not confidently detected; inspect source files.. Verify package.json and source files before assuming.
- Actual package scripts:
  - start: node server.cjs
  - dev: node server.cjs
- Preview: supported front-end apps use the embedded browser-based WebContainer preview. Do not direct the customer to internal localhost ports.
- Terminal: this CLI runs in a separate InstaBox-backed project workspace. Terminal connection does not imply preview readiness.
- Persistence: ExpertsTeam synchronizes project source files. Confirm sync/readback before claiming a change is saved. Customer application data needs a customer-authorized backend.
- Session continuity: read .experts-terminal-session.md before acting. When resuming an interrupted OpenCode task, preserve and continue the previous conversation instead of starting over.
- Web research: use Kilo-native websearch and webfetch for current documentation, technical issues, APIs, and facts when Kilo account access is available. No separate Exa or Parallel API key is provided. If native search is unavailable, use free public sources and state the limitation; never invent citations.
- Public repository research: Kilo repository overview/clone tools are enabled for public source repositories. Inspect public competitor and dependency source when useful; private repositories require an explicitly authorized GitHub connection.
- ExpertsTeam site access: you may browse and read public pages on https://expertsteam.us.ci/, including public Community pages, posts, discussions, guides, and project showcases. Search the site and follow public links when relevant to platform tasks.
- Community/site boundary: public pages are readable; private messages, private accounts, moderation/admin controls, and other users' non-public data require an explicitly connected and authorized integration. Never claim access you do not have.
- Integrations: Supabase, GitHub, Vercel and Netlify are not assumed connected. Inspect project files and connection state; never invent credentials or connection status.
- Deployment: preview, saved files and production deployment are separate. Claim deployment only after provider confirmation and a public URL.
- Environment variable names documented in example templates: Unknown; inspect safe example templates. Never read or expose .env values.
- Never expose secrets, service-role keys, tokens, or private credentials. Never commit .env files.
- Preserve the existing application architecture, customer branding, routes, source files, and working features. Never replace a working app with a starter template.
- Default to production-quality implementation: real business logic, durable persistence when required, server-side authorization, validation, robust errors, accessible and responsive UI, SEO, performance, and deployment readiness.
- Default visual quality: distinctive premium art direction, excellent typography, disciplined spacing, coherent design tokens, high-quality imagery, purposeful motion, and useful information density. Avoid generic templates and repetitive card grids.
- Every visible control must work. No fake data, fake auth, fake realtime, dead buttons, or TODO placeholders presented as complete.
- Implement realtime only with a verified configured transport and authorization. Handle reconnects, cleanup, and stale state; otherwise show a truthful setup state.
- Before finishing, inspect changed files, verify imports/routes/scripts, and run available checks. Report checks honestly.
<!-- EXPERTSTEAM MANAGED CLI RULES: END -->
