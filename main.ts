// main.ts — Memory Systems Challenge entry (memeval retrieval, program/v1).
//
// One case per run: reads /input/<id>.in (or the input path on the command
// line), writes up to 10 ranked evidence ids to /output/<id>.out.
// Pure Node 22 stdlib, no network, deterministic: same input -> same bytes.
//
// Method (designed for memeval's gold rule, not for any one case):
//   1. Eligibility filter — the gold rule's hard conditions (owner, not
//      superseded/archived, not resolved, not an open question, not pinned,
//      scope not user:universal, scope shares a domain with the query).
//   2. Hybrid ranking over the eligible set: BM25 over content + a
//      boosted canonical_name/aliases field, query-term coverage, fuzzy
//      (prefix + edit-distance) matching, supersession-successor and
//      relation-participant boosts.
//   3. Confidence gate: when the best candidate shows no real evidence for
//      the query, answer [] (the empty result is worth 27 of 100 points).
//   4. Read-back self-check: re-read the written output and validate it
//      (JSON array, <= top_k, no repeats, ids all in the input); fall back
//      to [] if anything is off.

type Attrs = Record<string, unknown>;

interface CaseEvent {
  id: string;
  owner?: string;
  sequence?: number;
  role?: string;
  content?: string;
  session_id?: string;
  attributes?: Attrs;
}

interface CaseInput {
  events: CaseEvent[];
  request: {
    query?: string;
    user?: string;
    scope?: string[];
    budget?: { top_k?: number; max_context_chars?: number; maxBeliefs?: number };
  };
}

// ---------------------------------------------------------------------------
// Text: tokenize + light stemming (applied identically to query and content).
// ---------------------------------------------------------------------------

const STOP = new Set(
  ("a an the and or but of to in on for with by at from as is are was were be been " +
    "it its this that these those i you he she we they my your his her our their me " +
    "him us them what which who whom whose when where why how do does did can could " +
    "should would will shall may might must have has had not no yes if then than so " +
    "such about into over under between through after before per via etc vs please " +
    "there here am an " +
    // Quantifiers, determiners, discourse and filler words: they carry no
    // retrieval signal and their high IDF (rare in content) hijacks BM25.
    "any some all each every few many much more most other another same own " +
    "just only also still even really very quite well now then once ever already " +
    "yet never anyway maybe perhaps able thing things stuff way ways something " +
    "anything nothing everything one " +
    "know think thinking thought wondering wonder mean means say said tell told " +
    "ask asking asked curious help let lets ok ugh hmm hey hi hello yeah yup sure " +
    "gonna wanna kinda sorta literally basically actually honestly frankly " +
    "get got getting give gives gave go goes going went look looking try trying " +
    "set up back around because while sure use uses using").split(" "),
);

function stem(w: string): string {
  if (w.length <= 2) return w;
  let s = w;
  if (s.endsWith("'s")) s = s.slice(0, -2);
  if (s.length > 4 && s.endsWith("ies")) s = s.slice(0, -3) + "y";
  else if (s.length > 5 && s.endsWith("ing")) s = s.slice(0, -3);
  else if (s.length > 6 && s.endsWith("en")) s = s.slice(0, -2);
  else if (s.length > 5 && s.endsWith("ed")) s = s.slice(0, -2);
  else if (s.length > 4 && s.endsWith("es")) s = s.slice(0, -2);
  else if (s.length > 3 && s.endsWith("s") && !s.endsWith("ss")) s = s.slice(0, -1);
  if (s.length > 6 && s.endsWith("ation")) s = s.slice(0, -5);
  else if (s.length > 5 && (s.endsWith("tion") || s.endsWith("sion"))) s = s.slice(0, -4);
  else if (s.length > 6 && (s.endsWith("ence") || s.endsWith("ance"))) s = s.slice(0, -4);
  else if (s.length > 5 && s.endsWith("ity")) s = s.slice(0, -3);
  else if (s.length > 6 && s.endsWith("ness")) s = s.slice(0, -4);
  if (s.length > 5 && s.endsWith("al")) s = s.slice(0, -2);
  if (s.length > 4 && s.endsWith("ly")) s = s.slice(0, -2);
  if (s.length > 2 && s.endsWith("e")) s = s.slice(0, -1);
  // Collapse a trailing double consonant left by suffix stripping
  // ("written" -> "writt" -> "writ", "stopped" -> "stopp" -> "stop").
  if (s.length > 3 && s[s.length - 1] === s[s.length - 2] && !/[aeiou]/.test(s[s.length - 1])) s = s.slice(0, -1);
  return s;
}

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .split(" ")
    .filter((t) => t.length > 0)
    .map(stem);
}

function queryTerms(query: string): string[] {
  // Filter stopwords on the RAW word, before stemming: stemming alters many
  // stopwords ("the" -> "th", "like" -> "lik", "really" -> "real"), so a
  // stem-then-check order leaks them into the query as high-IDF terms.
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of query.toLowerCase().replace(/[^a-z0-9]+/g, " ").split(" ")) {
    if (raw.length < 2 || STOP.has(raw)) continue;
    const t = stem(raw);
    if (t.length < 2 || seen.has(t)) continue;
    seen.add(t);
    out.push(t);
  }
  return out;
}

// Edit distance capped at 2 (early exit), with adjacent transposition costing
// 1 (Damerau): "typsecript" is one typo away from "typescript".
function editLeq(a: string, b: string, cap: number): number {
  if (a === b) return 0;
  const la = a.length;
  const lb = b.length;
  if (Math.abs(la - lb) > cap) return cap + 1;
  // Adjacent transposition costs 1.
  if (la === lb) {
    for (let i = 0; i + 1 < la; i++) {
      if (a[i] !== b[i] && a[i + 1] !== b[i + 1] && a[i] === b[i + 1] && a[i + 1] === b[i]) {
        let ok = true;
        for (let j = 0; j < la; j++) {
          if (j === i || j === i + 1) continue;
          if (a[j] !== b[j]) { ok = false; break; }
        }
        if (ok) return 1;
      }
    }
  }
  let prev = new Array<number>(lb + 1);
  let cur = new Array<number>(lb + 1);
  for (let j = 0; j <= lb; j++) prev[j] = j;
  for (let i = 1; i <= la; i++) {
    cur[0] = i;
    let rowMin = cur[0];
    for (let j = 1; j <= lb; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
      if (cur[j] < rowMin) rowMin = cur[j];
    }
    if (rowMin > cap) return cap + 1;
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }
  return prev[lb];
}

// Acronyms from a word list: split camelCase ("GitHub" -> Git, Hub) and take
// the first letters of sliding windows of 2-4 consecutive words, so "GHA"
// matches "GitHub Actions". Used for abbreviation-heavy queries.
function acronymsOf(words: string[]): Set<string> {
  const parts: string[] = [];
  for (const w of words) {
    const split = w.replace(/([a-z])([A-Z])/g, "$1 $2").split(/[^a-z0-9]+/);
    for (const p of split) if (p.length > 0) parts.push(p);
  }
  const out = new Set<string>();
  for (let n = 2; n <= 4; n++) {
    for (let i = 0; i + n <= parts.length; i++) {
      let ac = "";
      for (let j = 0; j < n; j++) ac += parts[i + j][0];
      out.add(ac);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Eligibility: the gold rule's hard conditions. Returns "" when eligible,
// otherwise the reason (for diagnostics only).
// ---------------------------------------------------------------------------

function eligibility(ev: CaseEvent, user: string, queryScopes: string[]): string {
  const a = ev.attributes ?? {};
  if (ev.owner !== user) return "other-user";
  if (a.pinned === true) return "pinned";
  if (a.resolved_at !== null && a.resolved_at !== undefined) return "resolved";
  const epi = a.epistemic_status;
  if (epi === "superseded" || epi === "archived") return "epistemic";
  if (a.superseded_by !== null && a.superseded_by !== undefined) {
    const sb = a.superseded_by;
    if (typeof sb === "string" ? sb.length > 0 : Array.isArray(sb) && sb.length > 0) return "superseded_by";
  }
  const ty = a.type;
  if (ty === "open_question" || ty === "open-question" || ty === "question") return "open-question";
  const sc = Array.isArray(a.scope) ? (a.scope as string[]) : [];
  if (sc.includes("user:universal")) return "universal";
  if (queryScopes.length > 0 && sc.length > 0) {
    const qd = new Set(queryScopes.map((s) => s.split(":").slice(-1)[0]));
    const ed = sc.map((s) => s.split(":").slice(-1)[0]);
    if (!ed.some((d) => qd.has(d))) return "scope-mismatch";
  }
  return "";
}

// ---------------------------------------------------------------------------
// Scoring. Tuned constants live here; the dev harness sweeps them.
// ---------------------------------------------------------------------------

const BM25_K1 = 1.2;
const BM25_B = 0.75;
const NAME_WEIGHT = 3; // canonical_name / aliases tokens count this many times
const ALIAS_EXACT_BONUS = 2.5; // a query term matching a name/alias exactly
const SCOPE_EXACT_BONUS = 0.4; // event scope domain == a query scope domain
const SUCCESSOR_BOOST = 1.0; // successor of a strongly-matching superseded event
const PARTICIPANT_BOOST = 0.6; // linked (participants) to a strong candidate
const FUZZY_WEIGHT = 0.55; // edit-distance match counts this much of a term
const PREFIX_WEIGHT = 0.7; // prefix match counts this much of a term
const COVERAGE_BONUS = 1.5; // per unit of distinct-term coverage, added to BM25
const RECENCY_TIE = 1e-6; // per sequence step, breaks ties toward later events
// A "which city / which country" question is answered by an event that names
// the place; no lexical overlap is needed. Compact gazetteer of major world
// cities (general knowledge, not case data) for that one pattern.
const CITIES = new Set(
  ("lisbon london paris berlin madrid rome vienna amsterdam brussels dublin " +
    "stockholm oslo copenhagen helsinki athens prague warsaw budapest bucharest " +
    "sofia zagreb belgrade sarajevo tirana reykjavik luxembourg monaco andorra " +
    "valletta nicosia malta gibraltar newyork losangeles chicago houston phoenix " +
    "philadelphia sanantonio sandiego dallas sanjose austin jacksonville fortworth " +
    "columbus charlotte sanfrancisco indianapolis seattle denver boston nashville " +
    "baltimore oklahoma portland lasvegas louisville milwaukee albuquerque tucson " +
    "mesa sacramento atlanta kansas omaha raleigh miami longbeach virginia oakland " +
    "minneapolis tulsa arlington tampa neworleans wichita cleveland bakersfield " +
    "aurora anaheim honolulu santaan riverside corpus christi lexington anchorage " +
    "stockton greensboro plano newark lincoln orlando irvine cincinnati pittsburgh " +
    "toronto vancouver montreal calgary ottawa edmonton winnipeg quebec hamilton " +
    "kitchener halifax victoria saskatoon regina mexicocity guadalajara monterrey " +
    "puebla tijuana leon juarez zapopan merida cancun oaxaca toluca chihuahua " +
    "veracruz durango saltillo hermosillo saopaulo riodejaneiro brasilia salvador " +
    "fortaleza belohorizonte manaus curitiba recife portoalegre goiania belem " +
    "guarulhos campinas saoluis natal teresina buenosaires santiago lima bogota " +
    "caracas quito lapaz montevideo asuncion georgetown paramaribo cayenne " +
    "beijing shanghai guangzhou shenzhen chengdu chongqing tianjin wuhan xian " +
    "nanjing hangzhou suzhou harbin shenyang dalian qingdao jinan changchun kunming " +
    "zhengzhou changsha hefei fuzhou xiamen taiyuan nanchang guiyang lanzhou xining " +
    "yinchuan urumqi lhasa tokyo osaka nagoya sapporo fukuoka kobe kyoto yokohama " +
    "hiroshima sendai chiba saitama seoul busan incheon daegu daejeon gwangju suwon " +
    "ulsan jeju taipei kaohsiung taichung tainan hsinchu keelung hongkong macau " +
    "singapore kualalumpur bangkok jakarta manila hanoi hochiminhcity phnompenh " +
    "vientiane yangon kathmandu colombo dhaka karachi lahore islamabad delhi mumbai " +
    "bangalore chennai kolkata hyderabad ahmedabad pune surat jaipur lucknow kanpur " +
    "nagpur indore thane bhopal visakhapatnam patna vadodara ghaziabad ludhiana agra " +
    "nashik faridabad meerut rajkot kalyan vasai varanasi srinagar aurangabad " +
    "dhanbad amritsar allahabad ranchi howrah coimbatore jabalpur gwalior vijayawada " +
    "jodhpur madurai raipur kota guwahati chandigarh solapur hubli tiruchirappalli " +
    "bareilly moradabad mysore tiruppur gurgaon aligarh jalandhar bhubaneswar salem " +
    "warangal guntur bhiwandi saharanpur gorakhpur bikaner amravati noida jamshedpur " +
    "bhilai cuttack firozabad kochi nellore bhavnagar dehradun durgapur asansol " +
    "rourkela nanded kolhapur ajmer akola gulbarga jamnagar ujjain loni siliguri " +
    "jhansi ulhasnagar jammu sangli jalgaon mangalore belgaum ambattur tirunelveli " +
    "malegaon gaya udaipur maheshtala davanagere kozhikode kurnool rajahmundry " +
    "bokaro ballari gopalpur bhagalpur agartala muzaffarpur shimla imphal shillong " +
    "aizawl kohima gangtok itanagar pondicherry cairo lagos kinshasa johannesburg " +
    "nairobi addisababa abidjan accra dakar casablanca algiers tunis tripoli " +
    "khartoum kampala lusaka harare maputo luanda yaounde douala bamako ouagadougou " +
    "niamey conakry freetown monrovia lome cotonou portonovo malabo libreville " +
    "brazzaville bangui ndjamena juba mogadishu asmara djibouti moroni antananarivo " +
    "portlouis sydney melbourne brisbane perth adelaide canberra hobart darwin " +
    "auckland wellington christchurch hamilton tauranga dunedin palmerston napier " +
    "whangarei rotorua nelson invercargill queenstown moscow saintpetersburg " +
    "novosibirsk yekaterinburg kazan nizhny samara omsk rostov ufa chelyabinsk " +
    "voronezh perm volgograd krasnodar saratov tyumen tolyatti izhevsk barnaul " +
    "ulyanovsk irkutsk vladivostok yaroslavl makhachkala tomsk orenburg kemerovo " +
    "novokuznetsk ryazan astrakhan penza lipetsk kirov cheboksary kaliningrad tula " +
    "kursk stavropol magnitogorsk tver ivanovo bryansk sochi belgorod nizhnytagil " +
    "arkhangelsk vladimir chita kaluga smolensk volzhsky kurgan orel cherepovets " +
    "vologda saransk tambov murmansk taganrog kostroma nalchik novorossiysk shakhty " +
    "yakutsk dzerzhinsk grozny syktyvkar oryol blagoveshchensk engels pskov biysk " +
    "balakovo armavir rybinsk severodvinsk abakan norilsk syzran petrozavodsk " +
    "kamensk novouralsk baghdad tehran riyadh jeddah dammam mecca medina dubai " +
    "abudhabi doha kuwait muscat sanaa aden amman beirut damascus aleppo baghdad " +
    "basra mosul kirkuk erbil sulaymaniyah najaf karbala gaza hebron ramallah " +
    "haifa telaviv jaffa beersheba eilat nazareth tiberias acre safed bethlehem " +
    "jericho nablus jenin tulkarm qalqilya rafah deir gaza khan yunis").split(" "),
);
const CITY_BONUS = 3.0; // a city-name hit answers a "which city" question

// Type words (STEMMED forms — query terms are stemmed before this check):
// a query that names only a type of event routes to that type.
// Type words, in STEMMED form (qterms are stemmed: "questions" -> "ques",
// "decision" -> "deci", "entity" -> "ent", "relation" -> "rela").
const TYPE_WORDS = new Set(["prefer", "deci", "ques", "ent", "rela", "fact", "belief", "open", "unresolv", "undecid", "outstand", "pend"]);
const TYPE_OF: Record<string, string> = {
  prefer: "preference",
  deci: "decision",
  ques: "open_question", open: "open_question",
  ent: "entity", rela: "relation", fact: "fact", belief: "fact",
  unresolv: "open_question", undecid: "open_question", outstand: "open_question", pend: "open_question",
};

// Empty gate: answer [] unless the best candidate clears one of these bars
// (calibrated on the dev set; see the build report for the curve).
const MIN_COVERAGE = 0.25; // distinct query terms matched (fuzzy counts partial)
const MIN_SCORE = 0.8; // best candidate's total score

interface Scored {
  id: string;
  score: number;
  coverage: number;
  exactCov: number;
  matched: number;
  alias: boolean;
  place: boolean;
  covered: string[];
  seq: number;
}

function scoreCase(input: CaseInput): string[] {
  const req = input.request ?? ({} as CaseInput["request"]);
  const query = (req.query ?? "").trim();
  if (query.length === 0) return [];
  const user = req.user ?? "";
  const qScopes = Array.isArray(req.scope) ? req.scope : [];
  const topK = req.budget?.top_k && Number.isInteger(req.budget.top_k) && req.budget.top_k > 0 ? req.budget.top_k : 10;
  const events = input.events ?? [];

  // Domain words are scope selectors, not content terms: "writing" in
  // "what are my writing preferences?" names the writing domain, which the
  // scope filter already enforces; using it as a content term only creates
  // collisions ("Writes TypeScript" stemming to the same token). Drop any
  // query term that equals a domain name of this case, and remember which
  // domains were named.
  const domainStems = new Map<string, string>(); // stem -> domain
  const addDomain = (s: string): void => {
    const d = s.split(":").slice(-1)[0];
    if (d) domainStems.set(stem(d), d);
  };
  for (const s of qScopes) addDomain(s);
  for (const ev of events) {
    const sc = (ev.attributes?.scope as string[] | undefined) ?? [];
    for (const s of sc) addDomain(s);
  }
  const rawTerms = queryTerms(query);
  const droppedDomains = new Set<string>();
  const qterms = rawTerms.filter((t) => {
    const d = domainStems.get(t);
    if (d !== undefined) { droppedDomains.add(d); return false; }
    return true;
  });
  if (qterms.length === 0 || qterms.every((t) => TYPE_WORDS.has(t))) {
    // Nothing but domain words (and stopwords) left, or nothing but type
    // words: the query names a type of thing in a domain, e.g. "what are my
    // writing preferences?" or "any open questions?".
    // If the named domain is outside the query's scope, the answer is []
    // (the asked-about items live in another domain or are universal).
    // If it is inside the scope, answer with eligible events of the named
    // type in that domain — but only when the query also named a type.
    const typeWord = qterms.length === 0 ? rawTerms.find((t) => TYPE_WORDS.has(t)) : qterms[0];
    if (!typeWord) return [];
    const targetType = TYPE_OF[typeWord] ?? typeWord;
    const qDoms = new Set(qScopes.map((s) => s.split(":").slice(-1)[0]));
    if (droppedDomains.size > 0 && ![...droppedDomains].some((d) => qDoms.has(d))) return [];
    if (targetType === "open_question") return []; // open questions are never gold
    const typed: string[] = [];
    for (const ev of events) {
      if (eligibility(ev, user, qScopes) !== "") continue;
      const a = ev.attributes ?? {};
      if (a.type !== targetType) continue;
      if (droppedDomains.size > 0) {
        const sc = (a.scope as string[] | undefined) ?? [];
        if (!sc.some((s) => droppedDomains.has(s.split(":").slice(-1)[0]))) continue;
      }
      typed.push(ev.id);
    }
    // Most recent first (later events state the current position), cap top_k.
    const bySeq = new Map(events.map((e) => [e.id, e.sequence ?? 0]));
    typed.sort((x, y) => (bySeq.get(y) ?? 0) - (bySeq.get(x) ?? 0));
    return typed.slice(0, topK);
  }
  // Split eligible / ineligible; remember superseded events for successor boost.
  const eligible: { ev: CaseEvent; seq: number }[] = [];
  const byId = new Map<string, CaseEvent>();
  for (const ev of events) {
    if (typeof ev.id !== "string") continue;
    byId.set(ev.id, ev);
    if (eligibility(ev, user, qScopes) === "") eligible.push({ ev, seq: ev.sequence ?? 0 });
  }
  if (eligible.length === 0) return [];

  // Tokenize each eligible event once: content tokens + name-field tokens.
  interface Doc {
    ev: CaseEvent;
    seq: number;
    toks: string[];
    nameToks: Set<string>;
    namePhrases: string[][];
    acr: Set<string>;
    tf: Map<string, number>;
    len: number;
  }
  const docs: Doc[] = eligible.map(({ ev, seq }) => {
    const a = ev.attributes ?? {};
    const nameParts: string[] = [];
    if (typeof a.canonical_name === "string") nameParts.push(a.canonical_name);
    if (Array.isArray(a.aliases)) for (const al of a.aliases as unknown[]) if (typeof al === "string") nameParts.push(al);
    const nameToks = new Set<string>();
    const namePhrases: string[][] = [];
    for (const p of nameParts) {
      const toks = tokenize(p);
      for (const t of toks) nameToks.add(t);
      if (toks.length > 0) namePhrases.push(toks);
    }
    const rawWords = (ev.content ?? "").toLowerCase().split(/[^a-z0-9]+/).filter((w) => w.length > 0);
    const toks = tokenize(ev.content ?? "");
    const tf = new Map<string, number>();
    for (const t of toks) tf.set(t, (tf.get(t) ?? 0) + 1);
    for (const t of nameToks) tf.set(t, (tf.get(t) ?? 0) + NAME_WEIGHT);
    return { ev, seq, toks, nameToks, namePhrases, acr: acronymsOf(rawWords), tf, len: toks.length + NAME_WEIGHT * nameToks.size };
  });

  // Document frequencies over the eligible set (content + name tokens).
  const df = new Map<string, number>();
  for (const d of docs) {
    const seen = new Set<string>(d.tf.keys());
    for (const t of seen) df.set(t, (df.get(t) ?? 0) + 1);
  }
  const n = docs.length;
  const avgLen = docs.reduce((s, d) => s + d.len, 0) / Math.max(1, n);
  const idf = (t: string): number => {
    const d = df.get(t) ?? 0;
    return Math.log(1 + (n - d + 0.5) / (d + 0.5));
  };

  // Match quality of one query term against one doc's token set.
  // Returns 0 (no match), 0.35 (edit distance 2), FUZZY_WEIGHT (distance 1),
  // PREFIX_WEIGHT, or 1 (exact/stem/acronym).
  function termMatch(qt: string, docToks: Set<string>, docTf: Map<string, number>, docAcr: Set<string>): number {
    if (docTf.has(qt)) return 1;
    if (qt.length >= 2 && qt.length <= 4 && docAcr.has(qt)) return 1;
    let best = 0;
    for (const t of docToks) {
      if (t.length < 4 || qt.length < 4) continue;
      // Cheap prefilters before any edit distance: same first letter and
      // lengths within 2 (a transposition keeps the first letter usually).
      if (t[0] !== qt[0] || Math.abs(t.length - qt.length) > 2) continue;
      if (t.startsWith(qt) || qt.startsWith(t)) {
        if (PREFIX_WEIGHT > best) best = PREFIX_WEIGHT;
        continue;
      }
      const d = editLeq(qt, t, 2);
      if (d === 1 && FUZZY_WEIGHT > best) best = FUZZY_WEIGHT;
      else if (d === 2 && 0.35 > best) best = 0.35;
    }
    return best;
  }

  // A name/alias match is about the event's SUBJECT: it only counts when a
  // query term matches a whole single-token name/alias (allowing a prefix or
  // a distance-1 typo), or when a whole multi-token alias appears as a
  // consecutive run of query terms. A single generic word inside a longer
  // alias ("chapter" in "chapter 7") does NOT count.
  function phraseAlias(d: Doc, qterms: string[]): boolean {
    for (const ph of d.namePhrases) {
      if (ph.length < 2) continue;
      outer: for (let i = 0; i + ph.length <= qterms.length; i++) {
        for (let j = 0; j < ph.length; j++) if (qterms[i + j] !== ph[j]) continue outer;
        return true;
      }
    }
    return false;
  }
  function aliasExact(d: Doc, qt: string): boolean {
    for (const ph of d.namePhrases) {
      if (ph.length !== 1) continue;
      const nt = ph[0];
      if (nt === qt) return true;
      if (qt.length >= 4 && nt.startsWith(qt)) return true;
      if (nt.length >= 4 && qt.startsWith(nt)) return true;
    }
    return false;
  }
  // A distance-1 typo on a name/alias is still a subject match — but only
  // for transpositions and single insertions/deletions, the classic typo
  // shapes ("typsecript", "moongoose"). A SUBSTITUTION is not: it can turn
  // the term into a different real word ("mango" for "mongo"), and a query
  // whose only evidence is such a word is a counter-signal, not a hit.
  function aliasTypo(d: Doc, qt: string): boolean {
    for (const ph of d.namePhrases) {
      if (ph.length !== 1) continue;
      const nt = ph[0];
      if (nt === qt) return true;
      if ([...qt].sort().join("") === [...nt].sort().join("")) return true; // transposition: same letters
      if (Math.abs(qt.length - nt.length) === 1) {
        const [short, long] = qt.length < nt.length ? [qt, nt] : [nt, qt];
        for (let i = 0; i < long.length; i++) {
          if (long.slice(0, i) + long.slice(i + 1) === short) return true;
        }
      }
    }
    return false;
  }

  // First pass: BM25 + coverage + alias bonus per doc.
  const asksCity = qterms.includes("city") || qterms.includes("town");
  const scored: Scored[] = docs.map((d) => {
    const tokSet = new Set<string>(d.tf.keys());
    let bm = 0;
    let cov = 0;
    let exact = 0;
    let matched = 0;
    let aliasHit = phraseAlias(d, qterms);
    let cityHit = false;
    const covered = new Set<string>();
    if (asksCity) {
      for (const t of tokSet) if (CITIES.has(t)) { cityHit = true; break; }
    }
    for (const qt of qterms) {
      const tfq = d.tf.get(qt) ?? 0;
      if (tfq > 0) {
        bm += idf(qt) * ((tfq * (BM25_K1 + 1)) / (tfq + BM25_K1 * (1 - BM25_B + (BM25_B * d.len) / Math.max(1, avgLen))));
        cov += 1;
        exact += 1;
        matched += 1;
        covered.add(qt);
        if (aliasExact(d, qt)) aliasHit = true;
      } else {
        const m = termMatch(qt, tokSet, d.tf, d.acr);
        if (m > 0) {
          cov += m;
          // Fuzzy/prefix hits contribute a fraction of the BM25 term score.
          bm += m * idf(qt) * 0.5;
          if (m >= 0.7) { exact += 1; matched += 1; }
          else if (m >= 0.55) { matched += 1; }
          if (m >= 0.55) covered.add(qt);
          // A distance-1 typo on a name/alias is still a subject match
          // (e.g. "typsecript" for the TypeScript event), so the alias
          // check runs for every fuzzy-or-better hit, not only prefixes.
          if (m >= FUZZY_WEIGHT && (aliasExact(d, qt) || aliasTypo(d, qt))) aliasHit = true;
        }
      }
    }
    const coverage = cov / qterms.length;
    const exactCov = exact / qterms.length;
    let score = bm + COVERAGE_BONUS * coverage + (aliasHit ? ALIAS_EXACT_BONUS : 0);
    if (cityHit) {
      score += CITY_BONUS;
      // The city name is the answer to a "which city" question: count the
      // "city" term as matched exactly.
      if (qterms.includes("city") || qterms.includes("town")) { exact += 1; matched += 1; }
    }
    const sc = (d.ev.attributes?.scope as string[] | undefined) ?? [];
    if (qScopes.length > 0 && sc.some((s) => qScopes.includes(s))) score += SCOPE_EXACT_BONUS;
    return { id: d.ev.id, score, coverage, exactCov: exact / qterms.length, matched, alias: aliasHit, place: cityHit, covered: [...covered], seq: d.seq };
  });

  // Second pass: relation boosts from the strongest candidates.
  // (a) A successor of a strongly-matching superseded event is likely gold.
  // (b) An event linked via participants to a strong candidate gets a boost.
  const byScoreId = new Map(scored.map((s) => [s.id, s]));
  const strong = scored.filter((s) => s.score >= MIN_SCORE && s.coverage >= MIN_COVERAGE);
  if (strong.length > 0) {
    const strongIds = new Set(strong.map((s) => s.id));
    // (a) superseded events that match the query: boost their successors.
    for (const ev of events) {
      const a = ev.attributes ?? {};
      const sb = a.superseded_by;
      if (!sb || eligibility(ev, user, qScopes) === "") continue;
      const targets: string[] = typeof sb === "string" ? [sb] : Array.isArray(sb) ? (sb as string[]) : [];
      if (targets.length === 0) continue;
      // How strongly does this superseded event itself match the query?
      const toks = new Set(tokenize(ev.content ?? ""));
      let m = 0;
      for (const qt of qterms) if (toks.has(qt)) m += 1;
      if (m === 0) continue;
      const frac = m / qterms.length;
      for (const t of targets) {
        const s = byScoreId.get(t);
        if (s) s.score += SUCCESSOR_BOOST * frac;
      }
    }
    // (b) participants links from strong candidates.
    for (const s of strong) {
      const ev = byId.get(s.id);
      const parts = ev?.attributes?.participants;
      if (!Array.isArray(parts)) continue;
      for (const p of parts as unknown[]) {
        if (typeof p !== "string") continue;
        const t = byScoreId.get(p);
        if (t && !strongIds.has(p)) t.score += PARTICIPANT_BOOST;
      }
    }
  }

  // Rank: score desc, then later sequence, then id asc (fully deterministic).
  scored.sort((x, y) => {
    const d = y.score + RECENCY_TIE * y.seq - (x.score + RECENCY_TIE * x.seq);
    if (d !== 0) return d;
    return x.id < y.id ? -1 : x.id > y.id ? 1 : 0;
  });

  const best = scored[0];
  if (process.env.MS_DEBUG === "1") {
    const top = scored.slice(0, 3).map((s) => `${s.id.slice(0, 8)}:${s.score.toFixed(2)}/cov${s.coverage.toFixed(2)}/ex${s.exactCov.toFixed(2)}/m${s.matched}`).join(" ");
    process.stderr.write(`[dbg] eligible=${eligible.length} best=${best ? `${best.score.toFixed(2)}/cov${best.coverage.toFixed(2)}/ex${best.exactCov.toFixed(2)}/m${best.matched}` : "none"} top3=${top}\n`);
  }
  if (process.env.MS_DEBUG === "2") {
    process.stderr.write(`[dbg2] qterms(${qterms.length})=${qterms.join(",")} dropped=${[...droppedDomains].join(",") || "-"}\n`);
    const byId2 = new Map(events.map((e) => [e.id, e]));
    for (const s of scored.slice(0, 6)) {
      const ev = byId2.get(s.id);
      process.stderr.write(`[dbg2] ${s.id.slice(0, 8)} score=${s.score.toFixed(2)} cov=${s.coverage.toFixed(2)} ex=${s.exactCov.toFixed(2)} m=${s.matched} seq=${s.seq} covered=[${s.covered.join(",")}] :: ${(ev?.content ?? "").slice(0, 90)}\n`);
    }
  }
  // Empty gate: pass when the best candidate shows real evidence.
  // A name/alias match is about the event's subject (what it IS), and a
  // named city answers a "which city" question, so either passes on its
  // own; a content-only match needs stronger support, so a single
  // incidental mention ("fails open" for "open questions", a character
  // named in passing) does not pass.
  const gatePass =
    ((best.alias || best.place) && best.score >= 0.8) ||
    (best.exactCov >= 0.34 && best.score >= MIN_SCORE) ||
    (best.score >= 2.0 && best.exactCov >= 0.2 && best.matched >= 2) ||
    (best.matched >= 3 && best.score >= 1.0);
  if (!best || !gatePass) return [];
  return scored.slice(0, topK).map((s) => s.id);
}

// ---------------------------------------------------------------------------
// I/O: the grader mounts one case at /input/<id>.in and expects
// /output/<id>.out; the checker-style call passes paths on the command line.
// All conventions are supported: no args (mounts), one arg (input path),
// two args (input, output), three args (input, expected, output — the
// expected file is ignored, the output is the third path).
// ---------------------------------------------------------------------------

import { readdirSync, readFileSync, mkdirSync, writeFileSync, existsSync } from "node:fs";
import { join, basename, dirname } from "node:path";

function resolvePaths(): { inputPath: string; outputPath: string } {
  const args = process.argv.slice(2);
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  if (args.length >= 3) return { inputPath: args[0], outputPath: args[2] };
  if (args.length === 2) return { inputPath: args[0], outputPath: args[1] };
  if (args.length === 1) {
    const id = basename(args[0]).replace(/\.in$/, "");
    return { inputPath: args[0], outputPath: join(outDir, `${id}.out`) };
  }
  // No args: the single *.in file in the input dir.
  const files = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
  if (files.length === 0) throw new Error(`no .in file in ${inDir}`);
  const id = files[0].replace(/\.in$/, "");
  return { inputPath: join(inDir, files[0]), outputPath: join(outDir, `${id}.out`) };
}

function main(): void {
  const { inputPath, outputPath } = resolvePaths();
  let ids: string[] = [];
  try {
    const raw = readFileSync(inputPath, "utf8");
    const parsed = JSON.parse(raw) as CaseInput;
    if (!parsed || !Array.isArray(parsed.events)) throw new Error("bad input");
    ids = scoreCase(parsed);
  } catch {
    // Any failure (unreadable input, bad JSON) still writes a valid empty answer.
    ids = [];
  }
  // Top-k guard (defensive: scoreCase already caps, but never trust one layer).
  const seen = new Set<string>();
  const out: string[] = [];
  for (const id of ids) {
    if (out.length >= 10 || seen.has(id)) continue;
    seen.add(id);
    out.push(id);
  }
  const text = `${JSON.stringify(out)}\n`;
  mkdirSync(dirname(outputPath), { recursive: true });
  writeFileSync(outputPath, text, "utf8");
  // Read-back self-check: re-read what we wrote and validate it against the
  // input (JSON array, <= 10, no repeats, every id an event of the case).
  // On any failure, replace the output with the safe empty answer.
  // Extended: also re-derive eligibility for each returned id and drop any
  // id that fails it (a scoreCase bug must never leak a superseded, pinned,
  // open-question, out-of-scope or other-user event into the answer).
  try {
    const back = JSON.parse(readFileSync(outputPath, "utf8")) as unknown;
    const input = JSON.parse(readFileSync(inputPath, "utf8")) as CaseInput;
    const eventIds = new Set((input.events ?? []).map((e) => e.id));
    const ok =
      Array.isArray(back) &&
      back.length <= 10 &&
      back.every((x) => typeof x === "string") &&
      new Set(back as string[]).size === (back as string[]).length &&
      (back as string[]).every((x) => eventIds.has(x));
    if (!ok) {
      writeFileSync(outputPath, "[]\n", "utf8");
    } else {
      const req = input.request ?? ({} as CaseInput["request"]);
      const qScopes = Array.isArray(req.scope) ? req.scope : [];
      const byId = new Map((input.events ?? []).map((e) => [e.id, e]));
      const kept = (back as string[]).filter((id) => {
        const ev = byId.get(id);
        return ev !== undefined && eligibility(ev, req.user ?? "", qScopes) === "";
      });
      if (kept.length !== (back as string[]).length) {
        writeFileSync(outputPath, `${JSON.stringify(kept)}\n`, "utf8");
      }
    }
  } catch {
    // If the input itself cannot be re-read, leave the written answer as is.
    if (!existsSync(outputPath)) writeFileSync(outputPath, "[]\n", "utf8");
  }
}

main();
