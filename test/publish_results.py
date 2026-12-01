import json
import os
from pathlib import Path

RESULTS_FILE = Path("benchmark_results.json")


def main():
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")

    if not RESULTS_FILE.exists():
        message = "## Benchmark Results\n\nNo benchmark results file was generated.\n"
        if summary_file:
            with open(summary_file, "a", encoding="utf-8") as f:
                f.write(message)
        print(message)
        return

    report = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    results = report.get("results", [])

    lines = [
        "# 🧪 Benchmark Results",
        "",
        f"**Commit:** `{report.get('metadata', {}).get('commit', 'unknown')}`",
        f"**Tests recorded:** {len(results)}",
        "",
        "| Algorithm | Avg. runtime per frame (ms) | Raw Pitch Accuracy | Raw Chroma Accuracy |",
        "|---|---:|---:|---:|",
    ]

    for result in results:
        name = result.get("algorithm", "unknown")
        runtime = result.get("timeperframe", 0)
        rpa = result.get("rpa")
        rca = result.get("rca")

        rpa_str = f"{rpa:.2%}" if rpa is not None else "N/A"

        rca_str = f"{rca:.2%}" if rca is not None else "N/A"

        lines.append(f"| {name} | {runtime:.4f} | {rpa_str} | {rca_str} |")

    markdown = "\n".join(lines) + "\n"

    # Print to logs as well
    print(markdown)

    # Publish to GitHub Actions summary
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(markdown)


if __name__ == "__main__":
    main()
