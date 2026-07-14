"""Optional semantic-compiler score targets from the local foundry library."""

from __future__ import annotations

from pathlib import Path

from beauty_sch.cdl import DeviceKind, ModelPatternDef, parse_cdl_file
from beauty_sch.drawing.problem import build_drawing_problem
from beauty_sch.visual import (
    EvaluationTier,
    SemanticPipelineConfig,
    StructuralSemanticRecognizer,
    VisualContext,
    synthesize_problem,
    validate_semantic_ir,
)
from tests.fixtures.cdl.mapping.example_mapping import example_mapping
from tests.private_fixtures import require_private_fixture

FOUNDRY_CDL = Path(
    "/data/home/foundary/SMIC_55LL/STD/SCC55NLL_HS_HVT_V2p1a/cdl/scc55nll_hs_hvt.cdl"
)
SCORE_TARGETS = (
    "HVT_MUX4HSV1",
    "HVT_CLKLAHAQHSV1",
    "HVT_SEDRNHSV1",
)


def test_foundry_score_targets_are_electrically_and_semantically_valid() -> None:
    path = require_private_fixture(FOUNDRY_CDL)
    mapping = example_mapping()
    mapping.model_patterns.insert(
        0,
        ModelPatternDef(
            pattern=r".*dio.*",
            kind=DeviceKind.DIODE,
            allowed_prefixes=("D",),
        ),
    )
    netlist = parse_cdl_file(path, mapping=mapping)

    for name in SCORE_TARGETS:
        problem = build_drawing_problem(netlist.subckts[name])
        semantic = StructuralSemanticRecognizer().recognize(
            problem,
            VisualContext(),
        )[0]
        assert validate_semantic_ir(semantic) == ()

        result = synthesize_problem(
            problem,
            config=SemanticPipelineConfig(repair_rounds=0),
        )
        electrical = result.evaluation.tier(EvaluationTier.ELECTRICAL)
        semantic_tier = result.evaluation.tier(EvaluationTier.SEMANTIC)
        assert electrical is not None and electrical.required_violation_count == 0
        assert semantic_tier is not None and semantic_tier.required_violation_count == 0
