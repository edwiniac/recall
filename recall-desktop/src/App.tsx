import { useState, useRef, useEffect, useCallback } from "react";
import "./App.css";

interface ChunkResult {
  chunk_id: string;
  file_name: string;
  file_path: string;
  page: number;
  line_start: number;
  line_end: number;
  score: number;
  text: string;
  source: string;
}

interface Citation {
  file_name: string;
  file_path: string;
  page: number;
  line_start: number;
  line_end: number;
  excerpt: string;
}

interface SearchResponse {
  query: string;
  results: ChunkResult[];
  total_found: number;
  search_time_ms: number;
  strategy: string;
}

interface AskResponse {
  query: string;
  answer: string;
  citations: Citation[];
  search_time_ms: number;
  generation_time_ms: number;
  model_used: string;
  confident: boolean;
}

function App() {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<ChunkResult[]>([]);
  const [answer, setAnswer] = useState<AskResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [mode, setMode] = useState<"search" | "ask">("ask");
  const [searchTime, setSearchTime] = useState(0);
  const [totalFound, setTotalFound] = useState(0);
  const [stats, setStats] = useState({ documents: 0, chunks: 0 });
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    inputRef.current?.focus();
    loadStats();
  }, []);

  const loadStats = useCallback(async () => {
    try {
      const res = await fetch("http://localhost:18791/stats");
      const data = await res.json();
      setStats(data);
    } catch {}
  }, []);

  const handleSearch = useCallback(async () => {
    if (!query.trim()) return;
    setLoading(true);
    setAnswer(null);
    try {
      const endpoint = mode === "ask" ? "ask" : "search";
      const res = await fetch(`http://localhost:18791/${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query.trim() }),
      });
      const data = await res.json();

      if (mode === "ask") {
        setAnswer(data as AskResponse);
        setResults([]);
        setSearchTime((data as AskResponse).search_time_ms + (data as AskResponse).generation_time_ms);
      } else {
        setResults((data as SearchResponse).results || []);
        setTotalFound((data as SearchResponse).total_found || 0);
        setSearchTime((data as SearchResponse).search_time_ms || 0);
      }
    } catch (err) {
      console.error("Search failed:", err);
    } finally {
      setLoading(false);
    }
  }, [query, mode]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter") {
      handleSearch();
    }
  };

  const openFile = (path: string) => {
    // On desktop, this opens the file
    window.open(`file://${path}`, "_blank");
  };

  const timeColor = searchTime < 300 ? "var(--success)" : searchTime < 600 ? "var(--warning)" : "var(--danger)";

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="header-left">
          <span className="logo">🕶️</span>
          <h1>Recall</h1>
        </div>
        <div className="header-right">
          <div className="mode-toggle">
            <button
              className={mode === "ask" ? "active" : ""}
              onClick={() => setMode("ask")}
            >
              Ask
            </button>
            <button
              className={mode === "search" ? "active" : ""}
              onClick={() => setMode("search")}
            >
              Search
            </button>
          </div>
          <div className="header-stats">
            <span className="stat">{stats.documents} docs</span>
            <span className="stat">{stats.chunks} chunks</span>
          </div>
        </div>
      </header>

      {/* Search Bar */}
      <div className="search-container">
        <div className="search-bar">
          <span className="search-icon">🔍</span>
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={mode === "ask" ? "Ask anything about your files..." : "Search your files..."}
            disabled={loading}
          />
          <button onClick={handleSearch} disabled={loading || !query.trim()}>
            {loading ? "..." : mode === "ask" ? "Ask" : "Search"}
          </button>
        </div>
        {searchTime > 0 && (
          <div className="search-meta">
            <span style={{ color: timeColor }}>
              {searchTime.toFixed(0)}ms
            </span>
            {totalFound > 0 && (
              <span className="found-count">{totalFound} results</span>
            )}
          </div>
        )}
      </div>

      {/* Main Content */}
      <main className="content">
        {/* Synthesized Answer (Ask mode) */}
        {answer && (
          <div className="answer-panel">
            <div className="answer-header">
              <span className={`confidence-badge ${answer.confident ? "confident" : "uncertain"}`}>
                {answer.confident ? "✓" : "⚠"}
              </span>
              <span className="answer-model">{answer.model_used}</span>
              <span className="answer-time">
                {(answer.search_time_ms + answer.generation_time_ms).toFixed(0)}ms total
              </span>
            </div>
            <div className="answer-text">{answer.answer}</div>
            {answer.citations.length > 0 && (
              <div className="citations">
                <h3>📎 Citations</h3>
                {answer.citations.map((c, i) => (
                  <button
                    key={i}
                    className="citation-card"
                    onClick={() => openFile(c.file_path)}
                  >
                    <span className="citation-file">{c.file_name}</span>
                    <span className="citation-loc">
                      Page {c.page}, Lines {c.line_start}–{c.line_end}
                    </span>
                    <span className="citation-excerpt">{c.excerpt.slice(0, 200)}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Search Results (Search mode) */}
        {mode === "search" && results.length > 0 && (
          <div className="results-list">
            {results.map((r, i) => (
              <div key={r.chunk_id || i} className="result-card" onClick={() => openFile(r.file_path)}>
                <div className="result-header">
                  <span className={`result-source source-${r.source}`}>
                    {r.source === "vector" ? "⟐" : r.source === "keyword" ? "⚡" : "✦"}
                  </span>
                  <span className="result-file">{r.file_name}</span>
                  <span className="result-score">{(r.score * 100).toFixed(1)}%</span>
                </div>
                <div className="result-location">
                  Page {r.page}, Lines {r.line_start}–{r.line_end}
                </div>
                <div className="result-text">{r.text.slice(0, 300)}{r.text.length > 300 ? "..." : ""}</div>
              </div>
            ))}
          </div>
        )}

        {/* Empty State */}
        {!loading && !answer && results.length === 0 && (
          <div className="empty-state">
            <div className="empty-icon">🕶️</div>
            <h2>Your files, your brain</h2>
            <p>
              {mode === "ask"
                ? "Ask questions about your documents. Recall searches everything and synthesizes answers with exact citations."
                : "Type anything — Recall searches across all your indexed files using semantic + keyword hybrid search."}
            </p>
            <div className="empty-hints">
              <span>Try:</span>
              <button onClick={() => { setQuery("What contracts do I have?"); handleSearch(); }}>
                "What contracts do I have?"
              </button>
              <button onClick={() => { setQuery("server architecture"); setMode("search"); }}>
                "server architecture"
              </button>
              <button onClick={() => { setQuery("What did we discuss about Q2 budget?"); }}>
                "What did we discuss about Q2 budget?"
              </button>
            </div>
          </div>
        )}
      </main>

      {/* Status Bar */}
      <footer className="status-bar">
        <span>🕶️ Recall v0.1</span>
        <span>100% offline · Zero telemetry</span>
        <span>{mode === "ask" ? "Ask mode" : "Search mode"}</span>
      </footer>
    </div>
  );
}

export default App;
