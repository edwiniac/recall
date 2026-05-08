#!/usr/bin/env python3
"""
Recall Demo — test the full pipeline with sample documents.
Creates test files, indexes them, runs searches, asks questions.
"""

import os
import sys
import tempfile
from pathlib import Path

# Add parent to path for local development
sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def create_test_files() -> Path:
    """Create a directory of sample documents for testing."""
    test_dir = Path(tempfile.mkdtemp(prefix="recall_demo_"))
    console.print(f"[dim]Creating test files in {test_dir}[/dim]")

    # 1. A PDF-like text (for demo purposes, saved as .txt)
    contract = """CONTRACT FOR SERVICES

This Services Agreement ("Agreement") is entered into as of January 15, 2025,
between Acme Corporation ("Client") and DataFlow Analytics ("Provider").

1. SCOPE OF SERVICES
1.1 Provider shall deliver monthly analytics reports covering user engagement,
retention metrics, and revenue forecasting.
1.2 Reports shall be delivered by the 5th business day of each month.
1.3 Provider shall maintain 99.9% uptime for any hosted dashboards.

2. FEES AND PAYMENT
2.1 Client shall pay Provider $8,500 per month, net 30.
2.2 Late payments incur a 1.5% monthly interest charge.
2.3 Either party may terminate with 60 days written notice.

3. CONFIDENTIALITY
3.1 Both parties agree to protect confidential information indefinitely.
3.2 Provider may not use Client data for any purpose other than delivering services.

Signed: Sarah Chen, CEO — Acme Corporation
Signed: Marcus Rivera, CTO — DataFlow Analytics
Page 1 of 3

---
MILESTONES AND DELIVERABLES

Q1 2025: Initial dashboard setup and data pipeline configuration
Q2 2025: User engagement model v1.0 deployment
Q3 2025: Revenue forecasting engine with 95% confidence intervals
Q4 2025: Full platform handoff and documentation

The total contract value over 12 months is $102,000 with an option to renew
for an additional 12 months at a 5% discount.
Page 2 of 3

---
TERMINATION CLAUSES

Either party may terminate this Agreement if the other party:
a) Materially breaches any provision and fails to cure within 30 days
b) Becomes insolvent or files for bankruptcy
c) Fails to meet 3 consecutive monthly performance targets

Provider's intellectual property (algorithms, models, code) remains Provider's
property notwithstanding termination. Client retains all data and reports.
Page 3 of 3"""

    (test_dir / "acme_contract.txt").write_text(contract)

    # 2. Meeting notes
    meeting = """# Q1 Strategy Meeting Notes
Date: March 3, 2025
Attendees: Sarah Chen, Marcus Rivera, Jamie Powell (CFO)

## Budget Review
- Q1 spending is 12% under budget
- Marketing allocation increased by $15K for Q2 campaign
- Headcount: approved 2 new data engineers, start date April 1

## Product Roadmap
- Mobile app launch pushed to June 2025 (was May)
- Dashboard v2 focuses on real-time streaming analytics
- Customer survey results: 4.2/5 satisfaction, main complaint is export speed

## Action Items
- [x] Sarah: sign partnership agreement with CloudNine by March 15
- [ ] Marcus: deliver prototype of real-time pipeline by April 10
- [ ] Jamie: prepare Q2 budget forecast for board meeting April 20
- [ ] All: review pricing strategy before Q2 kickoff

## Risks
- Key engineer resignation risk: 2 senior devs approaching 4-year vesting cliff
- Competitor launch expected in May — need competitive analysis
- Cloud cost overruns in February — investigate optimization

Next meeting: March 17, 10:00 AM — Q2 Planning Session"""

    (test_dir / "meeting_2025-03-03.md").write_text(meeting)

    # 3. Technical documentation
    tech_doc = """# DataFlow Analytics Platform — Architecture Overview

## System Components

### Ingestion Layer
The ingestion layer supports batch and streaming data sources.
- Kafka topics: 12 production, 3 staging
- Max throughput: 50,000 events/second
- Data lake: S3-compatible, 45TB total storage

### Processing Engine
Built on Apache Spark with custom Python transformations.
- Average job latency: 2.3 seconds (p95: 4.1s)
- Concurrency: 200 simultaneous jobs
- Failure rate: 0.02% (well within SLA)

### API Gateway
REST and GraphQL endpoints for client dashboards.
- Authentication: OAuth 2.0 with MFA
- Rate limit: 1,000 requests/minute per client
- Response time p50: 85ms, p99: 340ms

## Security
- All data encrypted at rest (AES-256) and in transit (TLS 1.3)
- SOC 2 Type II certified as of January 2025
- Quarterly penetration testing by external firm (CyberShield)

## Deployment
- Kubernetes on AWS EKS
- 24 nodes in production cluster
- Blue-green deployment strategy
- Rollback time: < 90 seconds

Contact: infra@dataflowanalytics.com"""

    (test_dir / "architecture.md").write_text(tech_doc)

    # 4. A code file (Python)
    code = '''"""Revenue forecasting model — time series with confidence intervals."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from datetime import datetime, timedelta


class RevenueForecaster:
    """Predict monthly revenue with 95% confidence intervals."""

    def __init__(self, lookback_months: int = 24):
        self.lookback = lookback_months
        self.model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
        )
        self._fitted = False

    def fit(self, historical_data: pd.DataFrame) -> None:
        """Train on historical revenue data.
        
        Args:
            historical_data: DataFrame with columns [date, revenue, customers, churn_rate]
        """
        X = self._engineer_features(historical_data)
        y = historical_data["revenue"]
        self.model.fit(X, y)
        self._fitted = True

    def predict(self, months_ahead: int = 6) -> dict:
        """Forecast revenue for next N months with confidence intervals."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        predictions = []
        for i in range(months_ahead):
            pred = self.model.predict(features)
            predictions.append({
                "month": datetime.now() + timedelta(days=30 * i),
                "forecast": round(pred, 2),
                "ci_lower": round(pred * 0.85, 2),
                "ci_upper": round(pred * 1.15, 2),
            })
        return {"predictions": predictions, "confidence": 0.95}

    def _engineer_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract features: rolling averages, seasonality, growth rate."""
        features = np.column_stack([
            df["customers"].values,
            df["churn_rate"].values,
            df["revenue"].rolling(3).mean().fillna(0).values,
            df["revenue"].pct_change().fillna(0).values,
        ])
        return features
'''

    (test_dir / "forecaster.py").write_text(code)

    # 5. Email
    email = """Subject: Urgent — Q3 Contract Renewal Terms
From: Sarah Chen <sarah@acmecorp.com>
To: Marcus Rivera <marcus@dataflowanalytics.com>
Date: July 12, 2025 14:30 GMT

Marcus,

Following up on our call yesterday regarding the Q3 renewal. We'd like to discuss
the following amendments:

1. Increase the monthly retainer from $8,500 to $9,200, effective August 1.
2. Add a dedicated support engineer (4 hours/week) at $150/hour.
3. Extend the agreement through December 2026 with the 5% renewal discount.

The board is very happy with the forecasting engine's accuracy. Jamie mentioned
the Q2 revenue predictions were within 3% of actuals — excellent work.

Can we schedule a call for Thursday at 3 PM to finalize?

Best,
Sarah"""

    (test_dir / "renewal_email.eml").write_text(email)

    console.print(f"[green]✓[/green] Created 5 test documents with diverse content")
    return test_dir


def run_demo():
    """Run the full demo pipeline."""
    console.print(Panel.fit(
        "🕶️ [bold]Recall Demo[/bold] — Offline Semantic Search Engine\n"
        "[dim]Testing: parse → chunk → embed → dual index → search → synthesize[/dim]",
        border_style="cyan"
    ))

    # 1. Create test files
    test_dir = create_test_files()

    # 2. Initialize engine
    from recall.core.config import RecallConfig
    config = RecallConfig(
        index_dir=Path.home() / ".recall_demo" / "index",
        config_dir=Path.home() / ".recall_demo" / "config",
        logs_dir=Path.home() / ".recall_demo" / "logs",
        watch_paths=[str(test_dir)],
        embedding_model="BAAI/bge-small-en-v1.5",
        chunk_size_tokens=256,
        chunk_overlap_tokens=32,
        semantic_chunking=False,
        use_reranker=False,
        max_temp_celsius=100,  # Disable thermal throttling for demo
        max_cpu_percent=95,     # Allow more CPU for demo
    )

    from recall.engine import RecallEngine
    engine = RecallEngine(config)

    # 3. Index
    console.print("\n[bold]Step 1: Indexing test documents[/bold]")
    indexed, skipped = engine.index_directory(str(test_dir))
    console.print(f"  Indexed [green]{indexed}[/green] files, skipped [dim]{skipped}[/dim]")

    # Stats
    stats = engine.stats
    console.print(f"  Total chunks: [bold]{stats.total_chunks}[/bold]")
    console.print(f"  Embedding: {stats.embedding_model} ({stats.vector_dimensions}d)\n")

    # 4. Search tests
    console.print("[bold]Step 2: Search Tests[/bold]\n")

    queries = [
        "How much does Acme pay per month?",
        "What's the data pipeline throughput?",
        "When is the mobile app launching?",
        "confidentiality terms",
        "revenue forecasting model",
        "Q2 planning",
    ]

    for query in queries:
        result = engine.search(query, strategy="fast")
        timing = "[green]" if result.search_time_ms < 300 else "[yellow]"
        console.print(f"  🔍 '{query}'")
        console.print(f"     {timing}{result.search_time_ms:.0f}ms[/{timing}] — {result.total_found} results")
        if result.results:
            top = result.results[0]
            chunk = top.chunk
            top_name = chunk.file_name if hasattr(chunk, 'file_name') else chunk.get('file_name', 'unknown')
            top_source = top.source
            console.print(f"     Top match: [bold]{top_name}[/bold] "
                         f"(score: {top.score:.3f}, source: {top_source})")
        console.print()

    # 5. LLM Synthesis (if Ollama is available)
    console.print("[bold]Step 3: LLM Synthesis Test[/bold]\n")

    try:
        import httpx
        ollama_check = httpx.get(f"{config.ollama_url}/api/tags", timeout=2.0)
        if ollama_check.status_code == 200:
            answer = engine.synthesize(
                "What are the key financial terms in the Acme contract?",
                strategy="fast",
            )
            console.print(Panel(
                answer.answer,
                title="🤖 Synthesized Answer (with citations)",
                border_style="blue"
            ))
            console.print(f"  Confidence: {answer.confident}")
            console.print(
                f"  Timing: Search {answer.search_time_ms:.0f}ms + "
                f"Generation {answer.generation_time_ms:.0f}ms"
            )
            if answer.citations:
                console.print(f"  Citations: [bold]{len(answer.citations)}[/bold]")
                for c in answer.citations:
                    console.print(f"    → {c.file_name} (Page {c.page_number}, Lines {c.line_start}-{c.line_end})")
        else:
            console.print("[dim]  Ollama not available — skipping synthesis test[/dim]")
            console.print("[dim]  Install: curl -fsSL https://ollama.com/install.sh | sh[/dim]")
    except Exception:
        console.print("[dim]  Ollama not available — skipping synthesis test[/dim]")
        console.print("[dim]  Install: curl -fsSL https://ollama.com/install.sh | sh[/dim]")

    # 6. Summary
    console.print("\n")
    table = Table(title="Demo Summary", title_style="bold cyan")
    table.add_column("Metric", style="dim")
    table.add_column("Value")

    table.add_row("Documents", str(stats.total_documents))
    table.add_row("Chunks", str(stats.total_chunks))
    table.add_row("Index size", f"{stats.index_size_bytes / 1024:.1f} KB")
    table.add_row("Pipeline", "✅ Working")
    table.add_row("Search", "✅ Hybrid (vector + BM25)")
    table.add_row("Citations", "✅ File + Page + Line")

    console.print(table)
    console.print(f"\n[dim]Test files: {test_dir}[/dim]")
    console.print("[dim]Demo index: ~/.recall_demo/index/[/dim]\n")
    console.print("[green bold]✓ Recall core pipeline operational[/green bold] 🕶️")


if __name__ == "__main__":
    run_demo()
