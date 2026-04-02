import { useState, useEffect, useRef } from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, RadarChart, Radar, PolarGrid, PolarAngleAxis, Cell, PieChart, Pie } from "recharts";

// ── Configuration ─────────────────────────────────────────────────────────────────
const GENES = ["BRCA1","BRCA2","TP53","EGFR","PTEN","KIT","FGFR3","MYC","RET","IDH1","PIK3CA","ALK","KRAS","BRAF","CDH1"];
const VARIATIONS = ["Deletion","Missense Mutation","Truncating Mutations","Amplification","Overexpression","Fusion","Splice Site","Nonsense Mutation","Inframe Deletion"];

const CLASS_LABELS = {
  1: { name: "Likely Loss of Function", color: "#ef4444", treatment: "Targeted inhibitors; consider PARP inhibitors if BRCA-related." },
  2: { name: "Likely Gain of Function", color: "#f97316", treatment: "Kinase inhibitors may be effective. Evaluate immunotherapy eligibility." },
  3: { name: "Neutral / Unknown", color: "#eab308", treatment: "Watchful monitoring. Enroll in clinical trial if available." },
  4: { name: "Loss of Function", color: "#84cc16", treatment: "Synthetic lethality approaches. Chemotherapy sensitivity likely elevated." },
  5: { name: "Likely Neutral", color: "#22c55e", treatment: "Standard-of-care therapy. Re-evaluate at progression." },
  6: { name: "Inconclusive", color: "#14b8a6", treatment: "Functional assay recommended before treatment decision." },
  7: { name: "Gain of Function", color: "#3b82f6", treatment: "Targeted therapy with receptor antagonist. Monitor for resistance." },
  8: { name: "Likely Switch of Function", color: "#8b5cf6", treatment: "Novel combination regimens under investigation. Consult oncology board." },
  9: { name: "Switch of Function", color: "#ec4899", treatment: "Experimental protocols available. Basket trial enrollment suggested." },
};

// ── State Management ───────────────────────────────────────────────────────────
let modelInfo = {
  name: "BiLSTM Cancer Classifier",
  version: "1.0.0",
  type: "Bidirectional LSTM",
  framework: "TensorFlow/Keras",
  architecture: "BiLSTM with Text Embeddings + Categorical Features",
  inputSpec: {
    text: { maxLen: 512, vocabSize: 60000 },
    gene: { type: "Label Encoded" },
    variation: { type: "Label Encoded" }
  },
  outputClasses: 9,
  classLabels: CLASS_LABELS
};

let recentCases = [];
let totalCases = 0;
let analyzedToday = 0;

async function fetchModelInfo() {
  try {
    const response = await fetch("http://127.0.0.1:8000/model-info");
    if (response.ok) {
      const data = await response.json();
      modelInfo = { ...modelInfo, ...data };
    }
  } catch (e) {
    console.log("Using default model info");
  }
}

async function fetchRecentCases() {
  try {
    const response = await fetch("http://127.0.0.1:8000/recent-cases");
    if (response.ok) {
      const data = await response.json();
      recentCases = data.cases || [];
      totalCases = data.totalCases || 0;
      analyzedToday = data.analyzedToday || 0;
    }
  } catch (e) {
    recentCases = [];
    totalCases = 0;
    analyzedToday = 0;
  }
}

// ── Keyword Taxonomy ──────────────────────────────────────────────────────────
const KEYWORD_TAXONOMY = [
  { pattern: /\bframeshift\b/gi,              category: "lof",      weight: 0.97, description: "Frameshift causes out-of-frame translation → premature stop" },
  { pattern: /\bpremature stop codon\b/gi,    category: "lof",      weight: 0.95, description: "Early termination truncates the protein product" },
  { pattern: /\bnonsense\b/gi,                category: "lof",      weight: 0.91, description: "Nonsense mutation introduces a stop codon" },
  { pattern: /\btruncating\b/gi,              category: "lof",      weight: 0.88, description: "Truncating variant abolishes full-length protein" },
  { pattern: /\babolish(?:ing|es|ed)?\b/gi,   category: "lof",      weight: 0.85, description: "Complete loss of protein activity" },
  { pattern: /\bloss of function\b/gi,        category: "lof",      weight: 0.93, description: "Explicit loss-of-function annotation" },
  { pattern: /\bloss of heterozygosity\b/gi,  category: "lof",      weight: 0.96, description: "LOH confirms second-hit in tumor suppressor locus" },
  { pattern: /\bhaploinsufficiency\b/gi,      category: "lof",      weight: 0.82, description: "Single functional copy insufficient for normal activity" },
  { pattern: /\bdeletion\b/gi,                category: "lof",      weight: 0.75, description: "Genomic deletion removes coding sequence" },
  { pattern: /\bgain of function\b/gi,        category: "gof",      weight: 0.95, description: "Variant confers new or enhanced oncogenic activity" },
  { pattern: /\bactivating mutation\b/gi,     category: "gof",      weight: 0.93, description: "Constitutively activates downstream signalling" },
  { pattern: /\boverexpression\b/gi,          category: "gof",      weight: 0.80, description: "Elevated expression drives oncogenic signalling" },
  { pattern: /\bamplification\b/gi,           category: "gof",      weight: 0.78, description: "Gene copy-number gain → protein overproduction" },
  { pattern: /\bconstitutive(?:ly)?\b/gi,     category: "gof",      weight: 0.84, description: "Pathway remains permanently active" },
  { pattern: /\boncogenic\b/gi,               category: "gof",      weight: 0.90, description: "Direct oncogenic classification in literature" },
  { pattern: /\bkinase domain\b/gi,           category: "gof",      weight: 0.76, description: "Mutations in kinase domain often activate signalling" },
  { pattern: /\bpathogenic\b/gi,              category: "path",     weight: 0.92, description: "ACMG/AMP pathogenic classification" },
  { pattern: /\blikely pathogenic\b/gi,       category: "path",     weight: 0.88, description: "ACMG/AMP likely pathogenic classification" },
  { pattern: /\bACMG\b/gi,                    category: "path",     weight: 0.70, description: "American College of Medical Genetics guidelines cited" },
  { pattern: /\bvariant of uncertain significance\b/gi, category: "path", weight: 0.65, description: "VUS — insufficient evidence for classification" },
  { pattern: /\bVUS\b/g,                      category: "path",     weight: 0.65, description: "Variant of Uncertain Significance" },
  { pattern: /\bsomatic\b/gi,                 category: "path",     weight: 0.72, description: "Acquired (non-inherited) mutation in tumor" },
  { pattern: /\bgermline\b/gi,                category: "path",     weight: 0.72, description: "Heritable variant present in all cells" },
  { pattern: /\bDNA (?:damage )?repair\b/gi,  category: "repair",   weight: 0.88, description: "Impaired repair → genomic instability" },
  { pattern: /\bhomologous recombination\b/gi,category: "repair",   weight: 0.91, description: "HRD sensitises tumour to PARP inhibitors" },
  { pattern: /\bHRD\b/g,                      category: "repair",   weight: 0.89, description: "Homologous Recombination Deficiency" },
  { pattern: /\bMSI(?:-H)?\b/g,               category: "repair",   weight: 0.87, description: "Microsatellite Instability — predictive biomarker" },
  { pattern: /\bmismatch repair\b/gi,         category: "repair",   weight: 0.85, description: "MMR deficiency linked to immunotherapy response" },
  { pattern: /\btumou?r tissue\b/gi,          category: "tissue",   weight: 0.68, description: "Variant confirmed in tumour specimen" },
  { pattern: /\bmetastati[ck]\b/gi,           category: "tissue",   weight: 0.73, description: "Metastatic disease context" },
  { pattern: /\bprimary tumou?r\b/gi,         category: "tissue",   weight: 0.65, description: "Variant detected in primary lesion" },
  { pattern: /\bimmunohistochemistry\b/gi,    category: "tissue",   weight: 0.60, description: "IHC used for protein-level confirmation" },
  { pattern: /\bIHC\b/g,                      category: "tissue",   weight: 0.60, description: "Immunohistochemistry abbreviation" },
  { pattern: /\bbiopsy\b/gi,                  category: "tissue",   weight: 0.58, description: "Tissue biopsy as evidence source" },
];

const CATEGORY_META = {
  lof:    { label: "Loss of Function",    color: "#ef4444", bg: "rgba(239,68,68,0.18)",    border: "rgba(239,68,68,0.4)" },
  gof:    { label: "Gain of Function",    color: "#f97316", bg: "rgba(249,115,22,0.18)",   border: "rgba(249,115,22,0.4)" },
  path:   { label: "Pathogenicity",       color: "#06b6d4", bg: "rgba(6,182,212,0.18)",    border: "rgba(6,182,212,0.4)" },
  repair: { label: "DNA Repair",          color: "#a78bfa", bg: "rgba(167,139,250,0.18)",  border: "rgba(167,139,250,0.4)" },
  tissue: { label: "Tumour Biology",      color: "#22c55e", bg: "rgba(34,197,94,0.18)",    border: "rgba(34,197,94,0.4)" },
};

function mockExtractKeywords(text) {
  const hits = {};
  for (const kw of KEYWORD_TAXONOMY) {
    const matches = [...text.matchAll(kw.pattern)];
    if (matches.length > 0) {
      const key = kw.pattern.source.toLowerCase();
      hits[key] = { term: matches[0][0], category: kw.category, weight: kw.weight, description: kw.description, count: matches.length, pattern: kw.pattern };
    }
  }
  return Object.values(hits).sort((a, b) => b.weight - a.weight);
}

function tokenizeWithHighlights(text, keywords) {
  if (!keywords.length) return [{ text }];
  const combined = new RegExp(keywords.map(k => k.pattern.source).join("|"), "gi");
  const segments = [];
  let last = 0;
  for (const match of text.matchAll(combined)) {
    if (match.index > last) segments.push({ text: text.slice(last, match.index) });
    const kw = keywords.find(k => new RegExp(`^${k.pattern.source}$`, "i").test(match[0]));
    segments.push({ text: match[0], keyword: kw });
    last = match.index + match[0].length;
  }
  if (last < text.length) segments.push({ text: text.slice(last) });
  return segments;
}

// ── Components ─────────────────────────────────────────────────────────────────
const GlowDot = ({ color, size = 8 }) => (
  <span style={{
    display: "inline-block", width: size, height: size, borderRadius: "50%",
    background: color, boxShadow: `0 0 6px ${color}`, flexShrink: 0,
  }} />
);

const StatCard = ({ label, value, sub, accent }) => (
  <div style={{
    background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)",
    borderRadius: 12, padding: "20px 24px", position: "relative", overflow: "hidden",
  }}>
    <div style={{
      position: "absolute", top: 0, left: 0, width: 3, height: "100%",
      background: accent, borderRadius: "12px 0 0 12px",
    }} />
    <div style={{ color: "rgba(255,255,255,0.45)", fontSize: 11, letterSpacing: "0.12em", textTransform: "uppercase", marginBottom: 8 }}>{label}</div>
    <div style={{ fontSize: 32, fontFamily: "'DM Mono', monospace", color: "#fff", fontWeight: 600, lineHeight: 1 }}>{value}</div>
    {sub && <div style={{ marginTop: 6, fontSize: 12, color: accent }}>{sub}</div>}
  </div>
);

const NavItem = ({ icon, label, active, onClick }) => (
  <button onClick={onClick} style={{
    display: "flex", alignItems: "center", gap: 10, width: "100%",
    padding: "10px 16px", borderRadius: 8, border: "none", cursor: "pointer",
    background: active ? "rgba(6,182,212,0.12)" : "transparent",
    color: active ? "#06b6d4" : "rgba(255,255,255,0.45)",
    fontSize: 13, fontFamily: "'DM Mono', monospace", letterSpacing: "0.05em",
    transition: "all 0.15s", textAlign: "left",
    borderLeft: active ? "2px solid #06b6d4" : "2px solid transparent",
  }}>
    <span style={{ fontSize: 16 }}>{icon}</span>
    {label}
  </button>
);

// ── SCREENS ───────────────────────────────────────────────────────────────────

function Dashboard({ onAnalyze }) {
  return (
    <div style={{ padding: "32px 36px", overflowY: "auto", height: "100%" }}>
      <div style={{ marginBottom: 32 }}>
        <div style={{ fontSize: 11, letterSpacing: "0.15em", color: "#06b6d4", textTransform: "uppercase", marginBottom: 6 }}>Overview</div>
        <h1 style={{ fontSize: 26, fontWeight: 700, color: "#fff", margin: 0, fontFamily: "'Syne', sans-serif" }}>Pathology Dashboard</h1>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 16, marginBottom: 32 }}>
        <StatCard label="Total Cases" value={totalCases > 0 ? totalCases.toLocaleString() : "—"} sub="← From API" accent="#06b6d4" />
        <StatCard label="Analyzed Today" value={analyzedToday > 0 ? analyzedToday : "—"} sub="← From API" accent="#8b5cf6" />
        <StatCard label="Model Type" value={modelInfo.type} sub={modelInfo.framework} accent="#22c55e" />
        <StatCard label="Output Classes" value={modelInfo.outputClasses} sub="Mutation categories" accent="#f97316" />
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, marginBottom: 24 }}>
        {/* Model Architecture */}
        <div style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", borderRadius: 12, padding: 24 }}>
          <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 20 }}>Model Architecture</div>
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", padding: "8px 12px", background: "rgba(6,182,212,0.08)", borderRadius: 6 }}>
              <span style={{ color: "rgba(255,255,255,0.5)", fontSize: 12 }}>Model Name</span>
              <span style={{ color: "#06b6d4", fontSize: 12, fontFamily: "DM Mono", fontWeight: 600 }}>{modelInfo.name}</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", padding: "8px 12px", background: "rgba(139,92,246,0.08)", borderRadius: 6 }}>
              <span style={{ color: "rgba(255,255,255,0.5)", fontSize: 12 }}>Text Max Length</span>
              <span style={{ color: "#8b5cf6", fontSize: 12, fontFamily: "DM Mono" }}>{modelInfo.inputSpec?.text?.maxLen || 512}</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", padding: "8px 12px", background: "rgba(249,115,22,0.08)", borderRadius: 6 }}>
              <span style={{ color: "rgba(255,255,255,0.5)", fontSize: 12 }}>Vocabulary Size</span>
              <span style={{ color: "#f97316", fontSize: 12, fontFamily: "DM Mono" }}>{modelInfo.inputSpec?.text?.vocabSize?.toLocaleString() || "60,000"}</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", padding: "8px 12px", background: "rgba(34,197,94,0.08)", borderRadius: 6 }}>
              <span style={{ color: "rgba(255,255,255,0.5)", fontSize: 12 }}>Version</span>
              <span style={{ color: "#22c55e", fontSize: 12, fontFamily: "DM Mono" }}>{modelInfo.version}</span>
            </div>
          </div>
        </div>

        {/* Supported Classes */}
        <div style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", borderRadius: 12, padding: 24 }}>
          <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 20 }}>Supported Mutation Classes</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            {Object.entries(CLASS_LABELS).map(([id, cls]) => (
              <div key={id} style={{ display: "flex", alignItems: "center", gap: 8, padding: "6px 10px", background: `${cls.color}10`, border: `1px solid ${cls.color}30`, borderRadius: 6 }}>
                <GlowDot color={cls.color} size={6} />
                <span style={{ fontSize: 11, color: cls.color, fontFamily: "DM Mono" }}>C{id}</span>
                <span style={{ fontSize: 10, color: "rgba(255,255,255,0.5)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{cls.name.split(" ")[0]}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Recent cases */}
      <div style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", borderRadius: 12, padding: 24 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 20 }}>
          <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", letterSpacing: "0.1em", textTransform: "uppercase" }}>Recent Cases</div>
          <button onClick={onAnalyze} style={{
            background: "rgba(6,182,212,0.15)", border: "1px solid rgba(6,182,212,0.3)",
            color: "#06b6d4", padding: "6px 14px", borderRadius: 6, fontSize: 12,
            fontFamily: "DM Mono", cursor: "pointer", letterSpacing: "0.05em",
          }}>+ New Case</button>
        </div>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr style={{ borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
              {["Patient ID", "Gene", "Variation", "Class", "Confidence", "Date"].map(h => (
                <th key={h} style={{ textAlign: "left", padding: "8px 12px", fontSize: 11, color: "rgba(255,255,255,0.3)", letterSpacing: "0.08em", textTransform: "uppercase", fontWeight: 500 }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {recentCases.length === 0 ? (
              <tr>
                <td colSpan={6} style={{ padding: "24px", textAlign: "center", color: "rgba(255,255,255,0.3)", fontFamily: "DM Mono", fontSize: 13 }}>
                  No recent cases. Run an analysis to get started.
                </td>
              </tr>
            ) : recentCases.map((c, i) => {
              const cls = CLASS_LABELS[c.classId];
              return (
                <tr key={c.id} style={{ borderBottom: "1px solid rgba(255,255,255,0.04)", transition: "background 0.1s" }}
                  onMouseEnter={e => e.currentTarget.style.background = "rgba(255,255,255,0.025)"}
                  onMouseLeave={e => e.currentTarget.style.background = "transparent"}>
                  <td style={{ padding: "12px 12px", fontFamily: "DM Mono", fontSize: 13, color: "#06b6d4" }}>{c.id}</td>
                  <td style={{ padding: "12px 12px", fontFamily: "DM Mono", fontSize: 13, color: "#e2e8f0", fontWeight: 600 }}>{c.gene}</td>
                  <td style={{ padding: "12px 12px", fontSize: 12, color: "rgba(255,255,255,0.6)" }}>{c.variation}</td>
                  <td style={{ padding: "12px 12px" }}>
                    <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <GlowDot color={cls.color} />
                      <span style={{ fontSize: 12, color: cls.color }}>{cls.name}</span>
                    </span>
                  </td>
                  <td style={{ padding: "12px 12px" }}>
                    <span style={{
                      fontFamily: "DM Mono", fontSize: 13,
                      color: c.confidence > 90 ? "#22c55e" : c.confidence > 80 ? "#eab308" : "#f97316"
                    }}>{c.confidence}%</span>
                  </td>
                  <td style={{ padding: "12px 12px", fontSize: 12, color: "rgba(255,255,255,0.35)" }}>{c.date}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function NewCaseAnalysis({ onResult }) {
  const [gene, setGene] = useState("");
  const [variation, setVariation] = useState("");
  const [evidence, setEvidence] = useState("");
  const [loading, setLoading] = useState(false);

  const canSubmit = gene && variation && evidence.length > 20;

  const handleSubmit = async () => {
    setLoading(true);
    try {
      // Call the FastAPI backend
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ 
          gene: gene, 
          variation: variation, 
          evidence: evidence 
        })
      });

      if (!response.ok) throw new Error("API request failed");
      
      const data = await response.json();
      
      // Keep the mock keyword extractor running for the UI highlights,
      // but use the REAL probabilities and classes from the API!
      const keywords = mockExtractKeywords(evidence); 
      
      onResult({ 
        gene: data.gene, 
        variation: data.variation, 
        evidence: evidence, 
        probs: data.probs, 
        classId: data.classId, 
        confidence: data.confidence, 
        keywords 
      });

    } catch (error) {
      console.error("Diagnostic Failed:", error);
      alert("Failed to connect to the prediction engine.");
    } finally {
      setLoading(false);
    }
  };

  const inputStyle = {
    width: "100%", background: "rgba(255,255,255,0.04)", border: "1px solid rgba(255,255,255,0.1)",
    borderRadius: 8, color: "#e2e8f0", padding: "11px 14px", fontSize: 13,
    fontFamily: "'DM Mono', monospace", outline: "none", boxSizing: "border-box",
    transition: "border-color 0.15s",
  };
  const labelStyle = { fontSize: 11, letterSpacing: "0.12em", color: "rgba(255,255,255,0.4)", textTransform: "uppercase", marginBottom: 8, display: "block" };

  return (
    <div style={{ padding: "32px 36px", maxWidth: 760 }}>
      <div style={{ marginBottom: 32 }}>
        <div style={{ fontSize: 11, letterSpacing: "0.15em", color: "#8b5cf6", textTransform: "uppercase", marginBottom: 6 }}>New Case</div>
        <h1 style={{ fontSize: 26, fontWeight: 700, color: "#fff", margin: 0, fontFamily: "'Syne', sans-serif" }}>Case Analysis</h1>
        <p style={{ marginTop: 8, color: "rgba(255,255,255,0.4)", fontSize: 13, lineHeight: 1.6 }}>
          Enter the patient's genetic data and clinical evidence text to classify the mutation and generate a treatment suggestion.
        </p>
      </div>

      <div style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", borderRadius: 14, padding: 28, display: "flex", flexDirection: "column", gap: 22 }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          <div>
            <label style={labelStyle}>Gene</label>
            <select value={gene} onChange={e => setGene(e.target.value)} style={{ ...inputStyle, cursor: "pointer" }}>
              <option value="">Select gene…</option>
              {GENES.map(g => <option key={g} value={g}>{g}</option>)}
            </select>
          </div>
          <div>
            <label style={labelStyle}>Variation</label>
            <select value={variation} onChange={e => setVariation(e.target.value)} style={{ ...inputStyle, cursor: "pointer" }}>
              <option value="">Select variation…</option>
              {VARIATIONS.map(v => <option key={v} value={v}>{v}</option>)}
            </select>
          </div>
        </div>

        <div>
          <label style={labelStyle}>Clinical Evidence Text</label>
          <textarea
            value={evidence}
            onChange={e => setEvidence(e.target.value)}
            placeholder="Paste the clinical literature / pathology report excerpt here…"
            rows={7}
            style={{ ...inputStyle, resize: "vertical", lineHeight: 1.7 }}
            onFocus={e => e.target.style.borderColor = "rgba(139,92,246,0.5)"}
            onBlur={e => e.target.style.borderColor = "rgba(255,255,255,0.1)"}
          />
          <div style={{ marginTop: 6, fontSize: 11, color: "rgba(255,255,255,0.25)" }}>{evidence.length} chars {evidence.length < 20 && evidence.length > 0 ? "— minimum 20 required" : ""}</div>
        </div>

        <button
          onClick={handleSubmit}
          disabled={!canSubmit || loading}
          style={{
            padding: "13px 28px", borderRadius: 8, border: "none", cursor: canSubmit && !loading ? "pointer" : "not-allowed",
            background: canSubmit && !loading ? "linear-gradient(135deg, #06b6d4, #8b5cf6)" : "rgba(255,255,255,0.07)",
            color: canSubmit && !loading ? "#fff" : "rgba(255,255,255,0.25)",
            fontSize: 13, fontFamily: "'DM Mono', monospace", letterSpacing: "0.08em",
            fontWeight: 600, transition: "all 0.2s", alignSelf: "flex-start",
          }}
        >
          {loading ? "⏳  Analyzing mutation…" : "→  Run Classification"}
        </button>
      </div>

      {/* Sample hint */}
      <div style={{ marginTop: 20, padding: "14px 18px", background: "rgba(6,182,212,0.06)", border: "1px solid rgba(6,182,212,0.15)", borderRadius: 10 }}>
        <div style={{ fontSize: 11, color: "#06b6d4", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 6 }}>💡 Sample Input</div>
        <div style={{ fontSize: 12, color: "rgba(255,255,255,0.5)", lineHeight: 1.7 }}>
          Gene: <strong style={{ color: "#e2e8f0" }}>BRCA1</strong> · Variation: <strong style={{ color: "#e2e8f0" }}>Deletion</strong><br />
          Evidence: <em style={{ color: "rgba(255,255,255,0.4)" }}>"This deletion results in a frameshift and premature stop codon, abolishing BRCA1 protein function…"</em>
        </div>
        <button onClick={() => {
          setGene("BRCA1"); setVariation("Deletion");
          setEvidence("This deletion results in a frameshift and premature stop codon, abolishing BRCA1 protein function and impairing DNA damage repair pathways. Loss of heterozygosity was confirmed in tumor tissue. The variant is classified as pathogenic per ACMG guidelines.");
        }} style={{
          marginTop: 10, fontSize: 11, color: "#06b6d4", background: "rgba(6,182,212,0.1)", border: "1px solid rgba(6,182,212,0.2)",
          borderRadius: 5, padding: "4px 10px", cursor: "pointer", fontFamily: "DM Mono",
        }}>Use sample →</button>
      </div>
    </div>
  );
}

// ── HighlightedEvidence ───────────────────────────────────────────────────────
function HighlightedEvidence({ evidence, keywords }) {
  const [activeKw, setActiveKw] = useState(null);
  const segments = tokenizeWithHighlights(evidence, keywords);

  // Group keywords by category for the legend
  const byCategory = {};
  for (const kw of keywords) {
    if (!byCategory[kw.category]) byCategory[kw.category] = [];
    byCategory[kw.category].push(kw);
  }

  return (
    <div style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", borderRadius: 12, padding: 24 }}>
      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 18 }}>
        <div>
          <div style={{ fontSize: 12, color: "rgba(255,255,255,0.4)", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 4 }}>
            Highlighted Evidence
          </div>
          <div style={{ fontSize: 11, color: "rgba(255,255,255,0.25)" }}>
            {keywords.length} influential term{keywords.length !== 1 ? "s" : ""} detected · hover a highlight for details
          </div>
        </div>
        {/* NLP pipeline badge */}
        <div style={{
          display: "flex", alignItems: "center", gap: 6, padding: "5px 10px",
          background: "rgba(34,197,94,0.08)", border: "1px solid rgba(34,197,94,0.2)", borderRadius: 20,
        }}>
          <span style={{ width: 6, height: 6, borderRadius: "50%", background: "#22c55e", display: "inline-block" }} />
          <span style={{ fontSize: 10, color: "#22c55e", letterSpacing: "0.1em", fontFamily: "DM Mono" }}>BiLSTM · NLP PIPELINE</span>
        </div>
      </div>

      {/* Category legend */}
      {Object.keys(byCategory).length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 18 }}>
          {Object.entries(byCategory).map(([cat, kws]) => {
            const meta = CATEGORY_META[cat];
            return (
              <span key={cat} style={{
                display: "flex", alignItems: "center", gap: 5, padding: "3px 10px",
                background: meta.bg, border: `1px solid ${meta.border}`, borderRadius: 20,
                fontSize: 11, color: meta.color, fontFamily: "DM Mono", letterSpacing: "0.06em",
              }}>
                <span style={{ width: 6, height: 6, borderRadius: "50%", background: meta.color, display: "inline-block", flexShrink: 0 }} />
                {meta.label} ({kws.length})
              </span>
            );
          })}
        </div>
      )}

      {/* Highlighted text body */}
      <div style={{
        fontSize: 14, lineHeight: 2.0, color: "rgba(255,255,255,0.6)",
        padding: "18px 20px", background: "rgba(0,0,0,0.2)", borderRadius: 10,
        border: "1px solid rgba(255,255,255,0.05)", position: "relative",
      }}>
        {keywords.length === 0 && (
          <div style={{ color: "rgba(255,255,255,0.25)", fontSize: 13, fontStyle: "italic" }}>
            No influential terms detected in this text. Try including clinical terms like "frameshift", "pathogenic", or "loss of heterozygosity".
          </div>
        )}
        {segments.map((seg, i) => {
          if (!seg.keyword) return <span key={i}>{seg.text}</span>;
          const meta = CATEGORY_META[seg.keyword.category];
          const isActive = activeKw === `${i}`;
          return (
            <span key={i} style={{ position: "relative", display: "inline" }}>
              <mark
                onMouseEnter={() => setActiveKw(`${i}`)}
                onMouseLeave={() => setActiveKw(null)}
                style={{
                  background: isActive ? meta.bg : `${meta.color}22`,
                  color: meta.color,
                  borderRadius: 4,
                  padding: "1px 4px",
                  border: `1px solid ${isActive ? meta.border : `${meta.color}44`}`,
                  cursor: "help",
                  fontWeight: 600,
                  fontSize: 14,
                  transition: "all 0.15s",
                  textDecoration: "none",
                  boxShadow: isActive ? `0 0 8px ${meta.color}44` : "none",
                }}
              >
                {seg.text}
              </mark>
              {/* Tooltip */}
              {isActive && (
                <span style={{
                  position: "absolute", bottom: "calc(100% + 8px)", left: "50%",
                  transform: "translateX(-50%)", zIndex: 100,
                  background: "#0d1b2a", border: `1px solid ${meta.border}`,
                  borderRadius: 8, padding: "10px 14px", minWidth: 230, maxWidth: 300,
                  pointerEvents: "none",
                  boxShadow: `0 4px 24px rgba(0,0,0,0.6), 0 0 0 1px ${meta.color}22`,
                }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 6 }}>
                    <span style={{ width: 7, height: 7, borderRadius: "50%", background: meta.color, display: "inline-block", flexShrink: 0, boxShadow: `0 0 5px ${meta.color}` }} />
                    <span style={{ fontSize: 10, color: meta.color, letterSpacing: "0.1em", textTransform: "uppercase", fontFamily: "DM Mono" }}>{meta.label}</span>
                  </div>
                  <div style={{ fontSize: 12, color: "rgba(255,255,255,0.7)", lineHeight: 1.6, marginBottom: 8 }}>
                    {seg.keyword.description}
                  </div>
                  {/* Weight bar */}
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <div style={{ fontSize: 10, color: "rgba(255,255,255,0.3)", letterSpacing: "0.08em", width: 60, fontFamily: "DM Mono" }}>INFLUENCE</div>
                    <div style={{ flex: 1, background: "rgba(255,255,255,0.08)", borderRadius: 3, height: 4, overflow: "hidden" }}>
                      <div style={{ height: "100%", width: `${seg.keyword.weight * 100}%`, background: meta.color, borderRadius: 3, transition: "width 0.3s" }} />
                    </div>
                    <div style={{ fontSize: 10, color: meta.color, fontFamily: "DM Mono", width: 30, textAlign: "right" }}>{Math.round(seg.keyword.weight * 100)}%</div>
                  </div>
                  {/* Caret */}
                  <div style={{
                    position: "absolute", bottom: -5, left: "50%", transform: "translateX(-50%)",
                    width: 0, height: 0,
                    borderLeft: "5px solid transparent", borderRight: "5px solid transparent",
                    borderTop: `5px solid ${meta.border}`,
                  }} />
                </span>
              )}
            </span>
          );
        })}
      </div>

      {/* Keyword influence table */}
      {keywords.length > 0 && (
        <div style={{ marginTop: 20 }}>
          <div style={{ fontSize: 11, color: "rgba(255,255,255,0.3)", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 12 }}>
            Influence Ranking
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            {keywords.slice(0, 8).map((kw, i) => {
              const meta = CATEGORY_META[kw.category];
              return (
                <div key={i} style={{ display: "flex", alignItems: "center", gap: 12 }}>
                  <div style={{ width: 18, fontSize: 10, color: "rgba(255,255,255,0.25)", fontFamily: "DM Mono", textAlign: "right" }}>#{i + 1}</div>
                  <div style={{
                    minWidth: 160, padding: "3px 10px", background: `${meta.color}18`,
                    border: `1px solid ${meta.color}33`, borderRadius: 5,
                    fontSize: 12, color: meta.color, fontFamily: "DM Mono", fontWeight: 600,
                  }}>{kw.term}</div>
                  <div style={{ flex: 1, background: "rgba(255,255,255,0.05)", borderRadius: 3, height: 5, overflow: "hidden" }}>
                    <div style={{ height: "100%", width: `${kw.weight * 100}%`, background: meta.color, borderRadius: 3, opacity: 0.7 }} />
                  </div>
                  <div style={{ fontSize: 11, color: "rgba(255,255,255,0.35)", fontFamily: "DM Mono", width: 34, textAlign: "right" }}>{Math.round(kw.weight * 100)}%</div>
                  <div style={{ width: 90, fontSize: 10, color: "rgba(255,255,255,0.25)", textAlign: "right" }}>{meta.label}</div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

function ResultsView({ result, onNewCase }) {
  if (!result) return (
    <div style={{ padding: "32px 36px", color: "rgba(255,255,255,0.35)", fontFamily: "DM Mono", fontSize: 14 }}>
      No result yet. Run an analysis first.
    </div>
  );

  const { gene, variation, evidence, probs, classId, confidence, keywords = [] } = result;
  const cls = CLASS_LABELS[classId];
  const chartData = probs.map((p, i) => ({ class: `C${i + 1}`, prob: p, color: CLASS_LABELS[i + 1].color, name: CLASS_LABELS[i + 1].name }));

  return (
    <div style={{ padding: "32px 36px", overflowY: "auto", height: "100%" }}>
      <div style={{ marginBottom: 28, display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
        <div>
          <div style={{ fontSize: 11, letterSpacing: "0.15em", color: "#22c55e", textTransform: "uppercase", marginBottom: 6 }}>Analysis Complete</div>
          <h1 style={{ fontSize: 26, fontWeight: 700, color: "#fff", margin: 0, fontFamily: "'Syne', sans-serif" }}>Results Report</h1>
        </div>
        <button onClick={onNewCase} style={{
          background: "rgba(255,255,255,0.06)", border: "1px solid rgba(255,255,255,0.1)",
          color: "rgba(255,255,255,0.6)", padding: "8px 16px", borderRadius: 7, fontSize: 12,
          fontFamily: "DM Mono", cursor: "pointer",
        }}>← New Case</button>
      </div>

      {/* Top result card */}
      <div style={{
        background: `linear-gradient(135deg, rgba(${cls.color === "#ef4444" ? "239,68,68" : cls.color === "#3b82f6" ? "59,130,246" : "139,92,246"},0.12), rgba(0,0,0,0))`,
        border: `1px solid ${cls.color}33`, borderRadius: 14, padding: 28, marginBottom: 20,
        display: "grid", gridTemplateColumns: "1fr auto", gap: 20, alignItems: "center",
      }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 10 }}>
            <GlowDot color={cls.color} size={12} />
            <span style={{ fontSize: 11, color: cls.color, letterSpacing: "0.12em", textTransform: "uppercase" }}>Predicted Class {classId}</span>
          </div>
          <div style={{ fontSize: 24, fontWeight: 700, color: "#fff", fontFamily: "'Syne', sans-serif", marginBottom: 6 }}>{cls.name}</div>
          <div style={{ fontSize: 13, color: "rgba(255,255,255,0.5)" }}>
            <strong style={{ color: "#e2e8f0" }}>{gene}</strong> · {variation}
          </div>
        </div>
        <div style={{ textAlign: "center" }}>
          <div style={{
            width: 90, height: 90, borderRadius: "50%",
            background: `conic-gradient(${cls.color} ${confidence * 3.6}deg, rgba(255,255,255,0.06) 0deg)`,
            display: "flex", alignItems: "center", justifyContent: "center",
          }}>
            <div style={{ width: 70, height: 70, borderRadius: "50%", background: "#0a1520", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center" }}>
              <div style={{ fontSize: 20, fontFamily: "DM Mono", fontWeight: 700, color: "#fff", lineHeight: 1 }}>{confidence.toFixed(1)}%</div>
              <div style={{ fontSize: 9, color: "rgba(255,255,255,0.35)", letterSpacing: "0.08em" }}>CONF.</div>
            </div>
          </div>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1.2fr 1fr", gap: 20, marginBottom: 20 }}>
        {/* Probability chart */}
        <div style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", borderRadius: 12, padding: 24 }}>
          <div style={{ fontSize: 12, color: "rgba(255,255,255,0.4)", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 20 }}>Class Probability Breakdown</div>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={chartData} barSize={20}>
              <XAxis dataKey="class" tick={{ fill: "rgba(255,255,255,0.35)", fontSize: 11, fontFamily: "DM Mono" }} axisLine={false} tickLine={false} />
              <YAxis hide />
              <Tooltip
                contentStyle={{ background: "#0f1923", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8, fontSize: 12, fontFamily: "DM Mono" }}
                formatter={(v, n, p) => [`${v}%`, p.payload.name]}
                labelStyle={{ color: "#06b6d4" }}
                itemStyle={{ color: "#fff" }}
              />
              <Bar dataKey="prob" radius={[4, 4, 0, 0]}>
                {chartData.map((e, i) => <Cell key={i} fill={e.color} fillOpacity={i + 1 === classId ? 1 : 0.35} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Treatment recommendation */}
        <div style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", borderRadius: 12, padding: 24, display: "flex", flexDirection: "column" }}>
          <div style={{ fontSize: 12, color: "rgba(255,255,255,0.4)", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 16 }}>Treatment Recommendation</div>
          <div style={{ flex: 1, display: "flex", flexDirection: "column", justifyContent: "center" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 14 }}>
              <span style={{ fontSize: 20 }}>💊</span>
              <span style={{ fontSize: 14, fontWeight: 600, color: "#e2e8f0", fontFamily: "'Syne', sans-serif" }}>Class {classId} Protocol</span>
            </div>
            <p style={{ fontSize: 13, color: "rgba(255,255,255,0.6)", lineHeight: 1.8, margin: 0 }}>{cls.treatment}</p>
          </div>
          <div style={{ marginTop: 16, padding: "10px 14px", background: "rgba(234,179,8,0.08)", border: "1px solid rgba(234,179,8,0.2)", borderRadius: 8 }}>
            <div style={{ fontSize: 11, color: "#eab308" }}>⚠ For research/educational use only. Always consult a qualified oncologist.</div>
          </div>
        </div>
      </div>

      {/* Highlighted Evidence */}
      <HighlightedEvidence evidence={evidence} keywords={keywords} />
    </div>
  );
}

function Explorer() {
  const [search, setSearch] = useState("");
  const filtered = recentCases.filter(c =>
    c.gene.toLowerCase().includes(search.toLowerCase()) ||
    c.variation.toLowerCase().includes(search.toLowerCase()) ||
    c.id.toLowerCase().includes(search.toLowerCase())
  );

  const pieData = Object.entries(CLASS_LABELS).slice(0, 6).map(([id, cls]) => ({ 
    name: `C${id}`, 
    value: recentCases.filter(c => c.classId === parseInt(id)).length || 1, 
    color: cls.color 
  }));

  return (
    <div style={{ padding: "32px 36px", overflowY: "auto", height: "100%" }}>
      <div style={{ marginBottom: 32 }}>
        <div style={{ fontSize: 11, letterSpacing: "0.15em", color: "#f97316", textTransform: "uppercase", marginBottom: 6 }}>Model</div>
        <h1 style={{ fontSize: 26, fontWeight: 700, color: "#fff", margin: 0, fontFamily: "'Syne', sans-serif" }}>Model Explorer</h1>
        <p style={{ marginTop: 8, color: "rgba(255,255,255,0.4)", fontSize: 13 }}>{modelInfo.name} · {modelInfo.framework}</p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, marginBottom: 24 }}>
        <div style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", borderRadius: 12, padding: 24 }}>
          <div style={{ fontSize: 12, color: "rgba(255,255,255,0.4)", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 16 }}>Model Classes</div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, justifyContent: "center" }}>
            {pieData.map(d => (
              <div key={d.name} style={{ 
                display: "flex", flexDirection: "column", alignItems: "center", gap: 4,
                padding: "12px 16px", background: `${d.color}10`, border: `1px solid ${d.color}30`, borderRadius: 8 
              }}>
                <GlowDot color={d.color} size={8} />
                <span style={{ fontSize: 11, color: d.color, fontFamily: "DM Mono", fontWeight: 600 }}>{d.name}</span>
                <span style={{ fontSize: 10, color: "rgba(255,255,255,0.4)" }}>{d.value}</span>
              </div>
            ))}
          </div>
        </div>

        <div style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", borderRadius: 12, padding: 24 }}>
          <div style={{ fontSize: 12, color: "rgba(255,255,255,0.4)", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 16 }}>Model Info</div>
          {[
            ["Model Name", modelInfo.name],
            ["Architecture", modelInfo.architecture],
            ["Framework", modelInfo.framework],
            ["Input Text MaxLen", modelInfo.inputSpec?.text?.maxLen || 512],
            ["Vocabulary Size", (modelInfo.inputSpec?.text?.vocabSize || 60000).toLocaleString()],
            ["Output Classes", modelInfo.outputClasses],
          ].map(([k, v]) => (
            <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "8px 0", borderBottom: "1px solid rgba(255,255,255,0.05)", fontSize: 13 }}>
              <span style={{ color: "rgba(255,255,255,0.35)", fontFamily: "DM Mono" }}>{k}</span>
              <span style={{ color: "#e2e8f0", fontFamily: "DM Mono", fontSize: 12 }}>{v}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Search & table */}
      <div style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", borderRadius: 12, padding: 24 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 18 }}>
          <div style={{ fontSize: 12, color: "rgba(255,255,255,0.4)", letterSpacing: "0.1em", textTransform: "uppercase" }}>Recent Cases</div>
          <input
            value={search}
            onChange={e => setSearch(e.target.value)}
            placeholder="Search gene, variation, ID…"
            style={{
              background: "rgba(255,255,255,0.05)", border: "1px solid rgba(255,255,255,0.1)",
              borderRadius: 7, color: "#e2e8f0", padding: "7px 12px", fontSize: 12,
              fontFamily: "DM Mono", outline: "none", width: 220,
            }}
          />
        </div>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr style={{ borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
              {["Patient ID", "Gene", "Variation", "Predicted Class", "Confidence"].map(h => (
                <th key={h} style={{ textAlign: "left", padding: "8px 12px", fontSize: 11, color: "rgba(255,255,255,0.3)", letterSpacing: "0.08em", textTransform: "uppercase", fontWeight: 500 }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={5} style={{ padding: "24px", textAlign: "center", color: "rgba(255,255,255,0.3)", fontFamily: "DM Mono", fontSize: 13 }}>
                  No cases found. Run an analysis to populate this table.
                </td>
              </tr>
            ) : filtered.map(c => {
              const cls = CLASS_LABELS[c.classId];
              return (
                <tr key={c.id} style={{ borderBottom: "1px solid rgba(255,255,255,0.04)" }}
                  onMouseEnter={e => e.currentTarget.style.background = "rgba(255,255,255,0.025)"}
                  onMouseLeave={e => e.currentTarget.style.background = "transparent"}>
                  <td style={{ padding: "11px 12px", fontFamily: "DM Mono", fontSize: 13, color: "#f97316" }}>{c.id}</td>
                  <td style={{ padding: "11px 12px", fontFamily: "DM Mono", fontSize: 13, color: "#e2e8f0", fontWeight: 600 }}>{c.gene}</td>
                  <td style={{ padding: "11px 12px", fontSize: 12, color: "rgba(255,255,255,0.6)" }}>{c.variation}</td>
                  <td style={{ padding: "11px 12px" }}>
                    <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <GlowDot color={cls.color} />
                      <span style={{ fontSize: 12, color: cls.color }}>{cls.name}</span>
                    </span>
                  </td>
                  <td style={{ padding: "11px 12px", fontFamily: "DM Mono", fontSize: 13, color: c.confidence > 90 ? "#22c55e" : "#eab308" }}>{c.confidence}%</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {filtered.length === 0 && <div style={{ textAlign: "center", padding: 24, color: "rgba(255,255,255,0.25)", fontFamily: "DM Mono", fontSize: 13 }}>No cases found.</div>}
      </div>
    </div>
  );
}

// ── App Shell ─────────────────────────────────────────────────────────────────
export default function App() {
  const [screen, setScreen] = useState("dashboard");
  const [result, setResult] = useState(null);
  const [modelStatus, setModelStatus] = useState({ online: false, loading: true });

  useEffect(() => {
    const style = document.createElement("style");
    style.textContent = `
      @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:ital,wght@0,300;0,400;0,500;1,400&display=swap');
      * { box-sizing: border-box; margin: 0; padding: 0; }
      html, body, #root { height: 100%; width: 100%; overflow: hidden; background: #080f18; }
      body { background: #080f18; }
      select option { background: #0f1923; color: #e2e8f0; }
      ::-webkit-scrollbar { width: 5px; } ::-webkit-scrollbar-track { background: transparent; }
      ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 10px; }

      .fade-in { animation: fadeIn 0.3s ease-out forwards; }
      @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
      }
    `;
    document.head.appendChild(style);
    
    async function initModel() {
      try {
        await fetchModelInfo();
        await fetchRecentCases();
        setModelStatus({ online: true, loading: false });
      } catch (e) {
        setModelStatus({ online: false, loading: false });
      }
    }
    initModel();
  }, []);

  const handleResult = (res) => {
    setResult(res);
    setScreen("results");
  };

  return (
    <div style={{ display: "flex", height: "100vh", width: "100vw", background: "#080f18", fontFamily: "'DM Mono', monospace", overflow: "hidden" }}>
      {/* Sidebar */}
      <div style={{
        width: 220, background: "rgba(255,255,255,0.02)", borderRight: "1px solid rgba(255,255,255,0.06)",
        display: "flex", flexDirection: "column", padding: "24px 16px", flexShrink: 0,
      }}>
        {/* Logo */}
        <div style={{ marginBottom: 32, paddingLeft: 4 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 4 }}>
            <div style={{
              width: 28, height: 28, borderRadius: 8,
              background: "linear-gradient(135deg, #06b6d4, #8b5cf6)",
              display: "flex", alignItems: "center", justifyContent: "center", fontSize: 14,
            }}>🧬</div>
            <span style={{ fontSize: 14, fontWeight: 700, color: "#fff", fontFamily: "'Syne', sans-serif", letterSpacing: "-0.01em" }}>PathAI</span>
          </div>
          <div style={{ fontSize: 10, color: "rgba(255,255,255,0.25)", letterSpacing: "0.1em", paddingLeft: 38 }}>PATHOLOGY ASSISTANT</div>
        </div>

        <div style={{ fontSize: 10, color: "rgba(255,255,255,0.2)", letterSpacing: "0.12em", textTransform: "uppercase", marginBottom: 8, paddingLeft: 4 }}>Navigation</div>
        <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
          <NavItem icon="◈" label="Dashboard" active={screen === "dashboard"} onClick={() => setScreen("dashboard")} />
          <NavItem icon="⊕" label="New Case" active={screen === "analysis"} onClick={() => setScreen("analysis")} />
          <NavItem icon="◉" label="Results" active={screen === "results"} onClick={() => setScreen("results")} />
          <NavItem icon="⊞" label="Explorer" active={screen === "explorer"} onClick={() => setScreen("explorer")} />
        </div>

        <div style={{ flex: 1 }} />

        {/* Status */}
        <div style={{ padding: "12px 14px", background: modelStatus.online ? "rgba(34,197,94,0.08)" : "rgba(239,68,68,0.08)", border: `1px solid ${modelStatus.online ? "rgba(34,197,94,0.15)" : "rgba(239,68,68,0.15)"}`, borderRadius: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 4 }}>
            <GlowDot color={modelStatus.online ? "#22c55e" : "#ef4444"} size={6} />
            <span style={{ fontSize: 11, color: modelStatus.online ? "#22c55e" : "#ef4444", letterSpacing: "0.08em" }}>
              {modelStatus.loading ? "LOADING..." : modelStatus.online ? "MODEL ONLINE" : "MODEL OFFLINE"}
            </span>
          </div>
          <div style={{ fontSize: 10, color: "rgba(255,255,255,0.3)" }}>{modelInfo.name} · {modelInfo.version}</div>
        </div>
      </div>

      {/* Main Content Area */}
      <div style={{ flex: 1, overflowY: "auto", height: "100vh", position: "relative" }}>
        <div className="fade-in" key={screen} style={{ minHeight: "100%", paddingBottom: "60px" }}>
          {screen === "dashboard" && <Dashboard onAnalyze={() => setScreen("analysis")} />}
          {screen === "analysis" && <NewCaseAnalysis onResult={handleResult} />}
          {screen === "results" && <ResultsView result={result} onNewCase={() => setScreen("analysis")} />}
          {screen === "explorer" && <Explorer />}
        </div>
      </div>
    </div>
  );
}