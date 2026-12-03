// Memory retrieval for the make.fun Memory Systems Challenge (memeval PMB).
//
// One file in, one file out: reads /input/<id>.in, writes /output/<id>.out
// as a JSON array of at most 10 event ids, ranked best first, or [] when no
// event supports the query. Deterministic, no clock, no randomness.
//
// Method:
//  1. Eligibility filter — the gold rule from the brief: only the asking
//     user's own events, not superseded/archived, not resolved, not an open
//     question, not pinned, scope not user:universal, and scope sharing a
//     domain with the query's scope (an event with no scope is in every
//     scope). Pinned facts, open questions, universal preferences and
//     superseded beliefs are never gold, so they never enter the ranking.
//  2. BM25 over the eligible events, with the content counted once, the
//     canonical_name counted three times and each alias four times, so a
//     query that names a belief by its canonical name or an alias ranks it
//     first. Query terms are expanded with a small synonym table and with
//     fuzzy matches (shared prefix or trigram overlap) so typos and
//     abbreviations (k8s, kube, TS, moongoose) still link to the belief.
//  3. A question about a city gets a bonus for events that name a city.
//  4. Empty result: when even the best event scores below the threshold,
//     the query has no supporting evidence and the answer is [].
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const TOP_K = 10;
const EMPTY_THRESHOLD = 4.5;

// Stopwords, as written; tokens are stemmed before they are checked here.
const STOP = new Set(
  ("a an the is are was were be been being do does did have has had will would shall should can could may might must " +
    "i you he she it we they me him her us them my your his its our their mine yours ours theirs this that these those " +
    "how what when where which who whom whose why in on at to for of with by from as and or but if then than so such no not " +
    "any some all each every other another more most much many few little own same").split(" "),
);

function stem(w: string): string {
  if (w.length > 4 && w.endsWith("ing")) return w.slice(0, -3);
  if (w.length > 3 && w.endsWith("ed")) return w.slice(0, -2);
  if (w.length > 3 && w.endsWith("es")) return w.slice(0, -2);
  if (w.length > 2 && w.endsWith("s") && !w.endsWith("ss")) return w.slice(0, -1);
  return w;
}

function toks(text: string): string[] {
  const out: string[] = [];
  for (const raw of (text || "").toLowerCase().match(/[a-z0-9]+/g) ?? []) {
    const s = stem(raw);
    if (s.length >= 2 && !STOP.has(s)) out.push(s);
  }
  return out;
}

// Small synonym table, keyed and valued by stemmed tokens. These are the
// ordinary abbreviations and near-names of the two domains (code, writing),
// not answers to any case: mongoose is a MongoDB ODM, k8s/kube are
// Kubernetes, TS is TypeScript, and so on.
const SYN: Record<string, string[]> = {
  mongoose: ["mongodb"],
  mongo: ["mongodb"],
  k8: ["kubernetes"],
  kube: ["kubernetes"],
  ts: ["typescript"],
  js: ["javascript"],
  db: ["database"],
  auth: ["authentication"],
  pov: ["viewpoint", "perspective"],
  viewpoint: ["pov"],
  novel: ["book"],
  book: ["novel"],
  ci: ["cicd"],
  cd: ["cicd"],
  react: ["reactj"],
  postgres: ["postgresql"],
  postgresql: ["postgres"],
};

// Major world cities, for "which city does the user live in?" style
// questions, where the answer is a place named in a conversation turn.
const CITIES = new Set(
  ("lisbon paris london berlin madrid rome amsterdam vienna prague dublin stockholm oslo helsinki copenhagen " +
    "athens barcelona milan munich zurich geneva brussels warsaw budapest bucharest sofia belgrade zagreb ljubljana " +
    "york los angeles san francisco chicago boston seattle austin denver miami atlanta portland toronto vancouver montreal " +
    "tokyo osaka kyoto seoul beijing shanghai shenzhen taipei singapore bangkok jakarta manila hanoi " +
    "sydney melbourne brisbane perth auckland wellington mumbai delhi bangalore chennai kolkata hyderabad pune " +
    "cairo lagos nairobi johannesburg accra casablanca marrakech dubai doha riyadh jeddah tel aviv jerusalem " +
    "sao paulo rio de janeiro buenos aires santiago lima bogota caracas havana san juan " +
    "moscow istanbul ankara reykjavik tallinn riga vilnius").split(" "),
);
const CITIES_MULTI = [
  "new york", "los angeles", "san francisco", "hong kong", "kuala lumpur", "cape town",
  "mexico city", "sao paulo", "rio de janeiro", "buenos aires", "abu dhabi", "st petersburg",
];

function trigrams(w: string): Set<string> {
  const out = new Set<string>();
  for (let i = 0; i + 2 < w.length; i++) out.add(w.slice(i, i + 3));
  return out;
}

// Fuzzy matches for a query term against the case vocabulary: a shared
// prefix, or trigram overlap of at least half. Catches typos such as
// "typsecript" for "typescript" and "moongoose" for "mongoose".
function fuzzyMatch(q: string, vocab: Set<string>): [string, number][] {
  const out: [string, number][] = [];
  if (q.length < 4) return out;
  const qt = trigrams(q);
  for (const v of vocab) {
    if (v === q || v.length < 4) continue;
    if (v.startsWith(q) || q.startsWith(v)) {
      out.push([v, 0.8]);
      continue;
    }
    if (q.length >= 5 && v.length >= 5 && qt.size > 0) {
      const vt = trigrams(v);
      let inter = 0;
      for (const t of qt) if (vt.has(t)) inter++;
      const union = qt.size + vt.size - inter;
      if (union > 0 && inter / union >= 0.5) out.push([v, 0.6]);
    }
  }
  return out;
}

type Attrs = Record<string, unknown>;
type Event = { id: string; owner: string; sequence: number; content: string; attributes?: Attrs };

// The gold rule: an event can be evidence only when it is eligible.
function eligible(e: Event, user: string, queryScope: string[]): boolean {
  const a = (e.attributes ?? {}) as Attrs;
  if (e.owner !== user) return false;
  if (a.epistemic_status === "superseded" || a.epistemic_status === "archived") return false;
  if (a.superseded_by) return false;
  if (a.resolved_at) return false;
  if (a.type === "open_question") return false;
  if (a.pinned) return false;
  const scope = (a.scope as string[] | undefined) ?? [];
  if (scope.includes("user:universal")) return false;
  if (queryScope.length > 0 && scope.length > 0 && !scope.some((s) => queryScope.includes(s))) return false;
  return true;
}

function retrieve(input: { events: Event[]; request: { query?: string; user: string; scope?: string[] } }): string[] {
  const req = input.request ?? ({} as { query?: string; user: string; scope?: string[] });
  const query = (req.query ?? "").trim();
  if (!query) return [];
  const qt = toks(query);
  if (qt.length === 0) return [];
  const queryScope = req.scope ?? [];
  const elig = input.events.filter((e) => eligible(e, req.user, queryScope));
  if (elig.length === 0) return [];

  // Weighted token counts per eligible event, plus each event's content
  // as one normalized string for the exact-phrase bonus below (computed
  // once here so the scoring loop does not re-tokenize every event).
  const docs: Map<string, number>[] = [];
  const enorms: string[] = [];
  for (const e of elig) {
    const a = (e.attributes ?? {}) as Attrs;
    const c = new Map<string, number>();
    const add = (t: string, w: number) => c.set(t, (c.get(t) ?? 0) + w);
    for (const t of toks(e.content ?? "")) add(t, 1);
    for (const t of toks(((a.canonical_name as string | undefined) ?? "").replace(/_/g, " "))) add(t, 3);
    for (const al of (a.aliases as string[] | undefined) ?? []) {
      for (const t of toks(al)) add(t, 4);
    }
    docs.push(c);
    enorms.push(toks(e.content ?? "").join(" "));
  }
  const vocab = new Set<string>();
  for (const c of docs) for (const t of c.keys()) vocab.add(t);

  // Query terms with weights: exact 1.0, synonyms 0.7, fuzzy 0.6-0.8.
  const qterms = new Map<string, number>();
  for (const t of qt) qterms.set(t, Math.max(qterms.get(t) ?? 0, 1.0));
  for (const t of qt) {
    for (const s of SYN[t] ?? []) {
      if (!qterms.has(s)) qterms.set(s, 0.7);
    }
  }
  for (const t of qt) {
    if (vocab.has(t)) continue;
    for (const [v, w] of fuzzyMatch(t, vocab)) {
      if (!qterms.has(v)) qterms.set(v, w);
    }
  }

  const n = docs.length;
  const df = new Map<string, number>();
  for (const c of docs) for (const t of c.keys()) df.set(t, (df.get(t) ?? 0) + 1);
  let totalLen = 0;
  for (const c of docs) for (const v of c.values()) totalLen += v;
  const avgdl = totalLen / Math.max(n, 1);
  const k1 = 1.2;
  const b = 0.75;
  const qlow = query.toLowerCase();
  const cityQ = qlow.includes("city") || qlow.includes("live in") || qlow.includes("lives in") || qlow.includes("based in");
  const qnorm = qt.join(" ");

  const scores: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = docs[i];
    let dl = 0;
    for (const v of c.values()) dl += v;
    let s = 0;
    for (const [t, qw] of qterms) {
      const tf = c.get(t);
      if (tf === undefined) continue;
      const d = df.get(t) ?? 0;
      const idf = Math.log(1 + (n - d + 0.5) / (d + 0.5));
      s += qw * idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * dl) / avgdl)));
    }
    const enorm = enorms[i];
    if (qnorm && enorm.includes(qnorm)) s += 2.0;
    const ai = (elig[i].attributes ?? {}) as Attrs;
    const aliasToks = new Set<string>();
    for (const al of (ai.aliases as string[] | undefined) ?? []) {
      for (const t of toks(al)) aliasToks.add(t);
    }
    const canonToks = new Set(toks(((ai.canonical_name as string | undefined) ?? "").replace(/_/g, " ")));
    for (const t of new Set(qt)) {
      if (aliasToks.has(t)) s += 1.5;
      else if (canonToks.has(t)) s += 1.0;
    }
    if (cityQ) {
      const clow = (elig[i].content ?? "").toLowerCase();
      const padded = ` ${clow} `;
      let hit = false;
      for (const city of CITIES) {
        if (padded.includes(` ${city} `)) {
          hit = true;
          break;
        }
      }
      if (!hit) {
        for (const mc of CITIES_MULTI) {
          if (clow.includes(mc)) {
            hit = true;
            break;
          }
        }
      }
      if (hit) s += 5.0;
    }
    scores.push(s);
  }

  const order = elig.map((_, i) => i).sort((x, y) => {
    if (scores[y] !== scores[x]) return scores[y] - scores[x];
    return elig[x].sequence - elig[y].sequence;
  });
  if (order.length === 0 || scores[order[0]] < EMPTY_THRESHOLD) return [];
  return order.slice(0, TOP_K).map((i) => elig[i].id);
}

function main(): void {
  let ids: string[] = [];
  try {
    const files = readdirSync(INPUT_DIR).filter((f) => f.endsWith(".in")).sort();
    const file = files[0];
    if (!file) return;
    const raw = readFileSync(join(INPUT_DIR, file), "utf8");
    const parsed = JSON.parse(raw) as { events: Event[]; request: { query?: string; user: string; scope?: string[] } };
    ids = retrieve(parsed);
    const outName = file.replace(/\.in$/, ".out");
    mkdirSync(OUTPUT_DIR, { recursive: true });
    writeFileSync(join(OUTPUT_DIR, outName), `${JSON.stringify(ids)}\n`, "utf8");
  } catch {
    // Any failure still writes a valid empty answer when the input was read.
    try {
      const files = readdirSync(INPUT_DIR).filter((f) => f.endsWith(".in")).sort();
      if (files[0]) {
        mkdirSync(OUTPUT_DIR, { recursive: true });
        writeFileSync(join(OUTPUT_DIR, files[0].replace(/\.in$/, ".out")), "[]\n", "utf8");
      }
    } catch {
      // Nothing more can be done.
    }
  }
}

main();
