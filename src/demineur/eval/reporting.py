"""Génération de rapports : Markdown (CI / GitHub Actions Summary), échecs et dashboard HTML."""
from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

from .decision_metrics import DecisionEvaluationReport
from .e2e_metrics import ApiLatencyReport, E2EEvaluationReport
from .regression import RegressionReport
from .robustness import RobustnessReport
from .vision_metrics import SubsetEvaluation, VisionEvaluationReport


def _pct(val: float | None) -> str:
    return "N/A" if val is None else f"{100.0 * val:.1f} %"


def _px(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.2f} px"


def _ms(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.2f} ms"


def render_failure_cases_markdown(
    reports: Sequence[VisionEvaluationReport],
) -> str:
    """Documente de manière structurée tous les cas d'échec (focus 3 ↔ 8 en priorité)."""
    lines: list[str] = ["# Documentation des cas d'échec", ""]
    total_all = sum(len(r.failure_cases) for r in reports)
    if total_all == 0:
        lines.append("_Aucun cas d'échec enregistré sur ce jeu d'évaluation._")
        return "\n".join(lines) + "\n"

    for rep in reports:
        lines.append(f"## Modèle `{rep.model_name}` ({len(rep.failure_cases)} cas)")
        lines.append("")
        if not rep.failure_cases:
            lines.append("_Aucun cas d'échec._")
            lines.append("")
            continue

        by_kind = Counter(fc.kind for fc in rep.failure_cases)
        lines.append("**Répartition par type d'erreur** :")
        lines.append("")
        for kind, count in by_kind.most_common():
            lines.append(f"- `{kind}` : **{count}**")
        lines.append("")

        # Prioriser les confusions 3 <-> 8 en haut du tableau
        def _priority(fc):
            is_38 = (fc.expected == "3" and fc.predicted == "8") or (
                fc.expected == "8" and fc.predicted == "3"
            )
            return (0 if is_38 else 1, fc.source, fc.kind, fc.sample_id)

        ordered = sorted(rep.failure_cases, key=_priority)
        lines.append(
            "| Priorité | Sample | Source | Type | Pos | Attendu | Prédit | "
            "Err. coins | Crop / Détail |"
        )
        lines.append("|---|---|---|---|---|---|---|---:|---|")
        for fc in ordered:
            is_38 = (fc.expected == "3" and fc.predicted == "8") or (
                fc.expected == "8" and fc.predicted == "3"
            )
            prio = "**3↔8**" if is_38 else "normal"
            pos = f"({fc.row},{fc.col})" if fc.row is not None else "-"
            err = _px(fc.corner_error_px) if fc.corner_error_px is not None else "-"
            detail = fc.crop_path or fc.detail or "-"
            lines.append(
                f"| {prio} | `{fc.sample_id}` | {fc.source} | `{fc.kind}` | {pos} | "
                f"`{fc.expected or '-'}` | `{fc.predicted or '-'}` | {err} | {detail} |"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def render_vision_markdown(
    reports: Sequence[VisionEvaluationReport],
    *,
    decision_reports: Sequence[DecisionEvaluationReport] = (),
    robustness_reports: Sequence[RobustnessReport] = (),
    e2e_reports: Sequence[E2EEvaluationReport] = (),
    api_reports: Sequence[ApiLatencyReport] = (),
    regression: RegressionReport | None = None,
) -> str:
    """Génère un rapport Markdown complet (benchmark P1, captures vs photos, 3 vs 8, E2E, API)."""
    lines: list[str] = ["# Rapport de métriques & benchmark — Démineur", ""]

    if regression is not None:
        status_icon = "PASS" if regression.passed else "FAIL"
        lines.append(f"## Gate de non-régression : **{status_icon}**")
        lines.append("")
        lines.append("| Scope | Métrique | Mesure | Seuil | Statut |")
        lines.append("|---|---|---:|---:|---|")
        for c in regression.checks:
            actual_s = "N/A" if c.actual is None else f"{c.actual:.4f}"
            st = "OK" if c.passed else "FAIL"
            lines.append(
                f"| `{c.scope}` | `{c.metric}` | {actual_s} | "
                f"{c.direction} {c.threshold:.4f} | **{st}** |"
            )
        lines.append("")

    if reports:
        if len(reports) >= 2:
            lines.append("## Synthèse comparative (meilleure approche par source)")
            lines.append("")
            lines.append(
                "| Source | Meilleur Exact Match | Meilleure Acc. cases | Latence p95 min |"
            )
            lines.append("|---|---|---|---|")
            for src in ("capture", "photo", "all"):
                valid = [r for r in reports if r.by_source[src].total_boards > 0]
                if not valid:
                    continue
                best_exact = max(valid, key=lambda r: r.by_source[src].exact_board_rate)
                best_acc = max(
                    valid, key=lambda r: r.by_source[src].classification.cell_accuracy
                )
                best_lat = min(valid, key=lambda r: r.by_source[src].latency.p95_ms)
                lines.append(
                    f"| **{src}** | `{best_exact.model_name}` "
                    f"({_pct(best_exact.by_source[src].exact_board_rate)}) | "
                    f"`{best_acc.model_name}` "
                    f"({_pct(best_acc.by_source[src].classification.cell_accuracy)}) | "
                    f"`{best_lat.model_name}` ({_ms(best_lat.by_source[src].latency.p95_ms)}) |"
                )
            lines.append("")

        lines.append("## Comparaison des approches Vision (séparé Captures vs Photos)")
        lines.append("")
        lines.append(
            "| Modèle | Source | Plateaux | Exact Match | Sans décalage | Err. coins (moy.) | "
            "Acc. cases | Macro-F1 | Conf. 3↔8 | Latence p50 / p95 |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rep in reports:
            for src in ("capture", "photo", "all"):
                sub = rep.by_source.get(src)
                if sub is None or sub.total_boards == 0:
                    continue
                c38 = sub.classification.confusion_3_vs_8
                c38_str = (
                    f"{c38.get('true_3_pred_8', 0)} / {c38.get('true_8_pred_3', 0)} "
                    f"({_pct(c38.get('mutual_confusion_rate', 0.0))})"
                )
                lines.append(
                    f"| `{rep.model_name}` | **{src}** | {sub.total_boards} | "
                    f"{_pct(sub.exact_board_rate)} | {_pct(sub.grid.unshifted_rate)} | "
                    f"{_px(sub.grid.mean_corner_error_px)} | "
                    f"{_pct(sub.classification.cell_accuracy)} | "
                    f"{_pct(sub.classification.macro_f1)} | "
                    f"{c38_str} | "
                    f"{_ms(sub.latency.p50_ms)} / {_ms(sub.latency.p95_ms)} |"
                )
        lines.append("")

        for rep in reports:
            lines.append(f"### Détail `{rep.model_name}`")
            lines.append("")
            all_sub = rep.by_source["all"]
            top_conf = all_sub.classification.top_confusions
            if top_conf:
                lines.append("**Top confusions de classes (toutes sources)** :")
                lines.append("")
                lines.append("| Attendu | Prédit | Occurrences |")
                lines.append("|---|---|---:|")
                for item in top_conf[:5]:
                    lines.append(
                        f"| `{item['expected']}` | `{item['predicted']}` | {item['count']} |"
                    )
                lines.append("")
            if rep.failure_cases:
                lines.append(f"**Cas d'échec documentés** ({len(rep.failure_cases)} premiers) :")
                lines.append("")
                lines.append("| Sample | Source | Type | Pos | Attendu | Prédit | Détail |")
                lines.append("|---|---|---|---|---|---|---|")
                for fc in rep.failure_cases[:15]:
                    pos = f"({fc.row},{fc.col})" if fc.row is not None else "-"
                    lines.append(
                        f"| `{fc.sample_id}` | {fc.source} | `{fc.kind}` | {pos} | "
                        f"`{fc.expected or '-'}` | `{fc.predicted or '-'}` | {fc.detail or '-'} |"
                    )
                lines.append("")
            else:
                lines.append("_Aucun cas d'échec enregistré sur ce jeu._")
                lines.append("")

    if decision_reports:
        lines.append("## Métriques Décision (Simulateur)")
        lines.append("")
        lines.append(
            "| Modèle | Difficulté | Parties | Victoires | Bloquées | Coups sûrs réellement sûrs | "
            "Coups invalides | Latence p95 |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for dr in decision_reports:
            safe_str = (
                f"{_pct(dr.safe_move_precision)} "
                f"({dr.certain_moves_truly_safe}/{dr.certain_moves_total})"
                if dr.safe_move_precision is not None
                else "N/A (0 coup certain)"
            )
            lines.append(
                f"| `{dr.model_name}` | {dr.difficulty} | {dr.games} | {_pct(dr.win_rate)} | "
                f"{_pct(dr.stuck_rate)} | {safe_str} | {dr.total_invalid_moves} | "
                f"{_ms(dr.latency.p95_ms)} |"
            )
        lines.append("")

    if e2e_reports:
        lines.append("## Bout en bout (Vision -> Décision -> Simulateur, Captures vs Photos)")
        lines.append("")
        lines.append(
            "| Pipeline | Source | Parties | Victoires | Plateaux lus 100% | "
            "Coups sûrs réellement sûrs | Invalides | Latence E2E p50 / p95 |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for er in e2e_reports:
            label = f"{er.vision_name} + {er.decision_name}"
            for src in ("capture", "photo", "all"):
                sub = er.by_source.get(src)
                if sub is None or sub.games == 0:
                    continue
                safe_s = (
                    f"{_pct(sub.safe_move_precision)} "
                    f"({sub.certain_moves_truly_safe}/{sub.certain_moves_total})"
                    if sub.safe_move_precision is not None
                    else "N/A"
                )
                lines.append(
                    f"| `{label}` | **{src}** | {sub.games} | {_pct(sub.win_rate)} | "
                    f"{_pct(sub.exact_board_read_rate)} | {safe_s} | "
                    f"{sub.total_invalid_moves} | "
                    f"{_ms(sub.e2e_latency.p50_ms)} / {_ms(sub.e2e_latency.p95_ms)} |"
                )
        lines.append("")

    if api_reports:
        lines.append("## Latence de l'API HTTP")
        lines.append("")
        lines.append("| Cible | Endpoint | Requêtes | Erreurs | Moy. | p50 | p95 | p99 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for ar in api_reports:
            for ep in ar.endpoints:
                lines.append(
                    f"| `{ar.target}` | `{ep.endpoint}` | {ep.requests} | {ep.errors} | "
                    f"{_ms(ep.latency.mean_ms)} | {_ms(ep.latency.p50_ms)} | "
                    f"{_ms(ep.latency.p95_ms)} | {_ms(ep.latency.p99_ms)} |"
                )
        lines.append("")

    if robustness_reports:
        lines.append("## Tests de robustesse (Flou, Rotation, Luminosité, Grille tronquée)")
        lines.append("")
        lines.append(
            "| Modèle | Source | Scénario | Catégorie | Crash | Exact Match | "
            "Acc. cases | Sans décalage |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|")
        for rr in robustness_reports:
            for src in ("capture", "photo", "all"):
                for sc in rr.by_source.get(src, []):
                    if sc.total == 0:
                        continue
                    lines.append(
                        f"| `{rr.model_name}` | {src} | `{sc.name}` | {sc.category} | "
                        f"{_pct(sc.crash_rate)} | {_pct(sc.exact_board_rate)} | "
                        f"{_pct(sc.mean_cell_accuracy)} | {_pct(sc.unshifted_rate)} |"
                    )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _render_grouped_bar_svg(
    title: str,
    items: list[tuple[str, float, float]],
    *,
    unit: str = "%",
    max_value: float = 100.0,
) -> str:
    """Rendu SVG léger comparant `capture` (bleu) vs `photo` (ambre) pour chaque modèle."""
    if not items:
        return ""
    max_v = max(max_value, max((max(c, p) for _, c, p in items), default=1.0), 1e-6)
    row_h = 46
    width = 620
    label_w = 210
    bar_max_w = 320
    height = 48 + len(items) * row_h

    bars: list[str] = [
        f"<text x='8' y='20' font-size='13' font-weight='600' fill='#0f172a'>"
        f"{html.escape(title)}</text>",
        "<rect x='430' y='8' width='12' height='12' fill='#2563eb' rx='2'/>"
        "<text x='446' y='18' font-size='11' fill='#334155'>Capture</text>",
        "<rect x='510' y='8' width='12' height='12' fill='#d97706' rx='2'/>"
        "<text x='526' y='18' font-size='11' fill='#334155'>Photo</text>",
    ]
    for idx, (label, cap_v, pho_v) in enumerate(items):
        y = 36 + idx * row_h
        short_lbl = label if len(label) <= 28 else "..." + label[-25:]
        cw = max(2.0, bar_max_w * (cap_v / max_v))
        pw = max(2.0, bar_max_w * (pho_v / max_v))
        bars.append(
            f"<text x='8' y='{y + 18}' font-size='11' fill='#1e293b'>"
            f"{html.escape(short_lbl)}</text>"
        )
        bars.append(
            f"<rect x='{label_w}' y='{y}' width='{cw:.1f}' height='14' fill='#2563eb' rx='3'/>"
        )
        bars.append(
            f"<text x='{label_w + cw + 6:.1f}' y='{y + 11}' font-size='11' fill='#1e293b'>"
            f"{cap_v:.1f} {unit}</text>"
        )
        bars.append(
            f"<rect x='{label_w}' y='{y + 18}' width='{pw:.1f}' height='14' fill='#d97706' rx='3'/>"
        )
        bars.append(
            f"<text x='{label_w + pw + 6:.1f}' y='{y + 29}' font-size='11' fill='#1e293b'>"
            f"{pho_v:.1f} {unit}</text>"
        )
    return (
        f"<svg width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
        f"style='background:#fff;border:1px solid #e2e8f0;border-radius:8px;margin:8px 8px 8px 0;'>"
        + "".join(bars)
        + "</svg>"
    )


def _render_confusion_matrix_html(sub: SubsetEvaluation) -> str:
    cls = sub.classification.classes
    mat = sub.classification.confusion_matrix
    if not mat:
        return "<p>Aucune donnée de classification.</p>"
    max_val = max((v for row in mat for v in row), default=1) or 1
    header = "".join(f"<th>{html.escape(c)}</th>" for c in cls)
    body_rows: list[str] = []
    for i, row in enumerate(mat):
        cells_html: list[str] = [f"<th>{html.escape(cls[i])}</th>"]
        for j, val in enumerate(row):
            is_38 = (cls[i] == "3" and cls[j] == "8") or (cls[i] == "8" and cls[j] == "3")
            intensity = val / max_val
            if i == j:
                bg = f"rgba(34, 197, 94, {0.12 + 0.65 * intensity:.2f})" if val > 0 else "#f8fafc"
            elif val > 0:
                bg = f"rgba(239, 68, 68, {0.22 + 0.65 * intensity:.2f})"
            else:
                bg = "#ffffff"
            border = "2px solid #dc2626" if is_38 else "1px solid #e2e8f0"
            cells_html.append(
                f"<td style='background:{bg};border:{border};text-align:center;'>{val}</td>"
            )
        body_rows.append("<tr>" + "".join(cells_html) + "</tr>")
    return (
        "<table class='cm'><thead><tr><th>GT \\ Pred</th>"
        + header
        + "</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table>"
    )


def render_dashboard_html(
    reports: Sequence[VisionEvaluationReport],
    *,
    decision_reports: Sequence[DecisionEvaluationReport] = (),
    robustness_reports: Sequence[RobustnessReport] = (),
    e2e_reports: Sequence[E2EEvaluationReport] = (),
    api_reports: Sequence[ApiLatencyReport] = (),
    regression: RegressionReport | None = None,
) -> str:
    """Génère un dashboard HTML autonome avec graphiques SVG comparatifs Captures vs Photos."""
    sections: list[str] = []

    if regression is not None:
        badge_cls = "pass" if regression.passed else "fail"
        badge_txt = "PASS" if regression.passed else "FAIL (RÉGRESSION)"
        rows = "".join(
            f"<tr><td><code>{html.escape(c.scope)}</code></td>"
            f"<td><code>{html.escape(c.metric)}</code></td>"
            f"<td>{'N/A' if c.actual is None else f'{c.actual:.4f}'}</td>"
            f"<td>{html.escape(c.direction)} {c.threshold:.4f}</td>"
            f"<td class='{'pass' if c.passed else 'fail'}'>{'OK' if c.passed else 'FAIL'}</td></tr>"
            for c in regression.checks
        )
        sections.append(
            f"<section><h2>Gate de non-régression "
            f"<span class='badge {badge_cls}'>{badge_txt}</span></h2>"
            f"<table><thead><tr><th>Scope</th><th>Métrique</th><th>Mesure</th>"
            f"<th>Seuil</th><th>Statut</th></tr></thead><tbody>{rows}</tbody></table></section>"
        )

    if reports:
        # Graphiques SVG comparatifs Captures vs Photos
        exact_items = [
            (
                r.model_name,
                100.0 * r.by_source["capture"].exact_board_rate,
                100.0 * r.by_source["photo"].exact_board_rate,
            )
            for r in reports
        ]
        corner_items = [
            (
                r.model_name,
                r.by_source["capture"].grid.mean_corner_error_px or 0.0,
                r.by_source["photo"].grid.mean_corner_error_px or 0.0,
            )
            for r in reports
        ]
        c38_items = [
            (
                r.model_name,
                100.0
                * float(
                    r.by_source["capture"].classification.confusion_3_vs_8.get(
                        "mutual_confusion_rate", 0.0
                    )
                ),
                100.0
                * float(
                    r.by_source["photo"].classification.confusion_3_vs_8.get(
                        "mutual_confusion_rate", 0.0
                    )
                ),
            )
            for r in reports
        ]
        lat_items = [
            (
                r.model_name,
                r.by_source["capture"].latency.p95_ms,
                r.by_source["photo"].latency.p95_ms,
            )
            for r in reports
        ]
        charts_html = (
            "<div class='charts'>"
            + _render_grouped_bar_svg(
                "Exact Board Match (%) — Captures vs Photos", exact_items, unit="%", max_value=100.0
            )
            + _render_grouped_bar_svg(
                "Erreur moyenne sur les coins (px) — plus bas = mieux",
                corner_items,
                unit="px",
                max_value=5.0,
            )
            + _render_grouped_bar_svg(
                "Confusion 3 ↔ 8 (%) — plus bas = mieux",
                c38_items,
                unit="%",
                max_value=10.0,
            )
            + _render_grouped_bar_svg(
                "Latence p95 (ms) — Captures vs Photos", lat_items, unit="ms", max_value=10.0
            )
            + "</div>"
        )

        comp_rows = []
        for rep in reports:
            for src in ("capture", "photo", "all"):
                sub = rep.by_source.get(src)
                if sub is None or sub.total_boards == 0:
                    continue
                c38 = sub.classification.confusion_3_vs_8
                comp_rows.append(
                    "<tr>"
                    f"<td><code>{html.escape(rep.model_name)}</code></td>"
                    f"<td><strong>{html.escape(src)}</strong></td>"
                    f"<td>{sub.total_boards}</td>"
                    f"<td>{_pct(sub.exact_board_rate)}</td>"
                    f"<td>{_pct(sub.grid.unshifted_rate)}</td>"
                    f"<td>{_px(sub.grid.mean_corner_error_px)}</td>"
                    f"<td>{_pct(sub.classification.cell_accuracy)}</td>"
                    f"<td>{_pct(sub.classification.macro_f1)}</td>"
                    f"<td>{c38.get('true_3_pred_8', 0)} / {c38.get('true_8_pred_3', 0)}</td>"
                    f"<td>{_ms(sub.latency.p50_ms)} / {_ms(sub.latency.p95_ms)}</td>"
                    "</tr>"
                )
        sections.append(
            "<section><h2>Benchmark Vision (Captures vs Photos)</h2>"
            + charts_html
            + "<table><thead><tr><th>Modèle</th><th>Source</th><th>Plateaux</th>"
            "<th>Exact Match</th><th>Sans décalage</th><th>Err. coins (moy.)</th>"
            "<th>Acc. cases</th><th>Macro-F1</th><th>3→8 / 8→3</th><th>Latence p50/p95</th>"
            "</tr></thead><tbody>"
            + "".join(comp_rows)
            + "</tbody></table></section>"
        )

        for rep in reports:
            cms = []
            for src in ("capture", "photo", "all"):
                sub = rep.by_source.get(src)
                if sub is not None and sub.total_boards > 0:
                    cms.append(
                        f"<div><h3>{html.escape(rep.model_name)} — {src}</h3>"
                        f"{_render_confusion_matrix_html(sub)}</div>"
                    )
            sections.append(
                "<section><h2>Matrices de confusion (encadré rouge = 3 vs 8)</h2>"
                + "".join(cms)
                + "</section>"
            )

    if e2e_reports:
        erows = []
        for er in e2e_reports:
            label = f"{er.vision_name} + {er.decision_name}"
            for src in ("capture", "photo", "all"):
                sub = er.by_source.get(src)
                if sub is None or sub.games == 0:
                    continue
                erows.append(
                    f"<tr><td><code>{html.escape(label)}</code></td><td><strong>{src}</strong></td>"
                    f"<td>{sub.games}</td><td>{_pct(sub.win_rate)}</td>"
                    f"<td>{_pct(sub.exact_board_read_rate)}</td>"
                    f"<td>{_pct(sub.safe_move_precision)}</td>"
                    f"<td>{sub.total_invalid_moves}</td>"
                    f"<td>{_ms(sub.e2e_latency.p50_ms)} / {_ms(sub.e2e_latency.p95_ms)}</td></tr>"
                )
        sections.append(
            "<section><h2>Bout en bout (Vision → Décision → Simulateur)</h2>"
            "<table><thead><tr><th>Pipeline</th><th>Source</th><th>Parties</th>"
            "<th>Victoires</th><th>Plateaux lus 100 %</th><th>Coups sûrs réellement sûrs</th>"
            "<th>Invalides</th><th>Latence E2E p50/p95</th></tr></thead><tbody>"
            + "".join(erows)
            + "</tbody></table></section>"
        )

    if decision_reports:
        drows = "".join(
            f"<tr><td><code>{html.escape(d.model_name)}</code></td><td>{d.difficulty}</td>"
            f"<td>{d.games}</td><td>{_pct(d.win_rate)}</td><td>{_pct(d.stuck_rate)}</td>"
            f"<td>{_pct(d.safe_move_precision)}</td><td>{d.total_invalid_moves}</td>"
            f"<td>{_ms(d.latency.p95_ms)}</td></tr>"
            for d in decision_reports
        )
        sections.append(
            "<section><h2>Benchmark Décision (Simulateur)</h2>"
            "<table><thead><tr><th>Modèle</th><th>Difficulté</th><th>Parties</th>"
            "<th>Victoires</th><th>Bloquées</th><th>Coups sûrs réellement sûrs</th>"
            "<th>Invalides</th><th>Latence p95</th></tr></thead><tbody>"
            + drows
            + "</tbody></table></section>"
        )

    if api_reports:
        arows = []
        for ar in api_reports:
            for ep in ar.endpoints:
                arows.append(
                    f"<tr><td><code>{html.escape(ar.target)}</code></td>"
                    f"<td><code>{html.escape(ep.endpoint)}</code></td>"
                    f"<td>{ep.requests}</td><td>{ep.errors}</td>"
                    f"<td>{_ms(ep.latency.mean_ms)}</td><td>{_ms(ep.latency.p50_ms)}</td>"
                    f"<td>{_ms(ep.latency.p95_ms)}</td><td>{_ms(ep.latency.p99_ms)}</td></tr>"
                )
        sections.append(
            "<section><h2>Latence de l'API HTTP</h2>"
            "<table><thead><tr><th>Cible</th><th>Endpoint</th><th>Requêtes</th><th>Erreurs</th>"
            "<th>Moy.</th><th>p50</th><th>p95</th><th>p99</th></tr></thead><tbody>"
            + "".join(arows)
            + "</tbody></table></section>"
        )

    if robustness_reports:
        rrows = []
        for rr in robustness_reports:
            for src in ("capture", "photo", "all"):
                for sc in rr.by_source.get(src, []):
                    if sc.total == 0:
                        continue
                    rrows.append(
                        f"<tr><td><code>{html.escape(rr.model_name)}</code></td><td>{src}</td>"
                        f"<td><code>{html.escape(sc.name)}</code></td><td>{sc.category}</td>"
                        f"<td>{_pct(sc.crash_rate)}</td><td>{_pct(sc.exact_board_rate)}</td>"
                        f"<td>{_pct(sc.mean_cell_accuracy)}</td><td>{_pct(sc.unshifted_rate)}</td></tr>"
                    )
        sections.append(
            "<section><h2>Tests de robustesse</h2>"
            "<table><thead><tr><th>Modèle</th><th>Source</th><th>Scénario</th><th>Catégorie</th>"
            "<th>Crash</th><th>Exact Match</th><th>Acc. cases</th><th>Sans décalage</th>"
            "</tr></thead><tbody>" + "".join(rrows) + "</tbody></table></section>"
        )

    return f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <title>Dashboard Métriques — Démineur</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 24px; color: #0f172a; background: #f8fafc;
    }}
    h1 {{ margin-bottom: 16px; }}
    section {{
      background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
      padding: 18px; margin-bottom: 20px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
    }}
    .charts {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 6px 10px; text-align: left; }}
    th {{ background: #f1f5f9; }}
    table.cm {{ width: auto; font-size: 12px; margin-bottom: 16px; }}
    .badge {{
      display: inline-block; padding: 2px 10px; border-radius: 999px;
      font-size: 12px; margin-left: 8px;
    }}
    .pass {{ color: #166534; background: #dcfce7; font-weight: 600; }}
    .fail {{ color: #991b1b; background: #fee2e2; font-weight: 600; }}
    code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>Dashboard de métriques & benchmark — Démineur</h1>
  {"".join(sections)}
</body>
</html>
"""


def write_report_bundle(
    out_dir: str | Path,
    reports: Sequence[VisionEvaluationReport],
    *,
    decision_reports: Sequence[DecisionEvaluationReport] = (),
    robustness_reports: Sequence[RobustnessReport] = (),
    e2e_reports: Sequence[E2EEvaluationReport] = (),
    api_reports: Sequence[ApiLatencyReport] = (),
    regression: RegressionReport | None = None,
) -> dict[str, Path]:
    """Écrit le bundle complet : JSON, Markdown, HTML et documentation des cas d'échec."""
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)

    json_path = base / "report.json"
    md_path = base / "report.md"
    html_path = base / "dashboard.html"
    failures_json_path = base / "failure_cases.json"
    failures_md_path = base / "failure_cases.md"

    payload = {
        "vision": [r.to_dict() for r in reports],
        "decision": [d.to_dict() for d in decision_reports],
        "robustness": [rr.to_dict() for rr in robustness_reports],
        "e2e": [er.to_dict() for er in e2e_reports],
        "api": [ar.to_dict() for ar in api_reports],
        "regression": regression.to_dict() if regression is not None else None,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = render_vision_markdown(
        reports,
        decision_reports=decision_reports,
        robustness_reports=robustness_reports,
        e2e_reports=e2e_reports,
        api_reports=api_reports,
        regression=regression,
    )
    md_path.write_text(md, encoding="utf-8")

    html_doc = render_dashboard_html(
        reports,
        decision_reports=decision_reports,
        robustness_reports=robustness_reports,
        e2e_reports=e2e_reports,
        api_reports=api_reports,
        regression=regression,
    )
    html_path.write_text(html_doc, encoding="utf-8")

    all_failures = [
        {"model": r.model_name, **fc.__dict__}
        for r in reports
        for fc in r.failure_cases
    ]
    failures_json_path.write_text(
        json.dumps(all_failures, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    failures_md_path.write_text(render_failure_cases_markdown(reports), encoding="utf-8")

    return {
        "json": json_path,
        "markdown": md_path,
        "html": html_path,
        "failures": failures_json_path,
        "failures_markdown": failures_md_path,
    }
