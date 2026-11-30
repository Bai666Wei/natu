"""Tests for the polyketide reduction-state tailoring axis.

The axis adds a third tailoring dimension alongside chirality and
N-methylation: how far the beta-carbon of a polyketide extension unit was
reduced (keto -> oh -> ene -> red, the order in which KR, DH and ER act).
It exists because no structural fingerprint tried so far recovers that
order -- ECFP on free acids, ECFP on thioesters and FEATMORGAN all score a
3-step pair HIGHER than a 1-step pair -- while the extender-unit axis is
ranked correctly by FEATMORGAN and is therefore left to the fingerprint.

VERIFICATION STATUS -- please read before trusting a failure here.

The rest of this suite follows the rule that every expected value was
confirmed by running the real function first. That was not possible for
the chemistry half of this file: it was written in an environment without
PIKAChU, so the expected ReductionState values in
TestGetReductionState are REASONED, NOT CONFIRMED. They encode what the
GroupDefiner patterns in natu.variants are intended to match. If one of
them fails, suspect the pattern before suspecting the molecule, and use
scripts/check_reduction_state.py to see what the classifier actually does
across a whole SMILES table.

TestLoadTailoringScores, TestConfig and TestReductionVariantsFile carry
no such caveat -- they are pure dictionary, YAML and TSV behaviour with
nothing guessed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pikachu.general import read_smiles

from natu.matrix import load_tailoring_scores
from natu.variants import (Modification, ReductionState, compute_variants,
                           get_reduction_state, get_reduction_variants)

# Taken verbatim from the PKS alphabet built for the NATU x Norine work.
MALONYL_KETO = "CC(=O)CC(=O)O"
MALONYL_OH = "CC(O)CC(=O)O"
MALONYL_ENE = "C/C=C/C(=O)O"
MALONYL_RED = "CCCC(=O)O"
METHYLMALONYL_KETO = "CC(=O)C(C)C(=O)O"
METHYLMALONYL_RED = "CCC(C)C(=O)O"
MALONYL_KETO_THIOESTER = "CC(=O)CC(=O)SC"
MALONYL_RED_THIOESTER = "CCCC(=O)SC"

# From the project's own packaged substrate list.
ALANINE = "C[C@H](N)C(=O)O"
VALINE = "CC(C)[C@H](N)C(=O)O"
NORVALINE = "CCC[C@H](N)C(=O)O"   # same saturated skeleton as a reduced PKS unit


class TestGetReductionState:
    """Classification only: the four states already exist as separate rows in
    the SMILES table, so the function labels them rather than generating them."""

    @pytest.mark.parametrize("smiles,expected", [
        (MALONYL_KETO, ReductionState.KETO),
        (MALONYL_OH, ReductionState.OH),
        (MALONYL_ENE, ReductionState.ENE),
        (MALONYL_RED, ReductionState.RED),
        (METHYLMALONYL_KETO, ReductionState.KETO),
        (METHYLMALONYL_RED, ReductionState.RED),
    ])
    def test_labels_each_reduction_state(self, smiles, expected):
        assert get_reduction_state(read_smiles(smiles)) is expected

    @pytest.mark.parametrize("smiles,expected", [
        (MALONYL_KETO_THIOESTER, ReductionState.KETO),
        (MALONYL_RED_THIOESTER, ReductionState.RED),
    ])
    def test_handles_the_thioester_spelling_too(self, smiles, expected):
        """The alphabet may write C1 as a free acid or as an S-methyl thioester
        standing in for S-ACP, so both forms carry patterns."""
        assert get_reduction_state(read_smiles(smiles)) is expected

    @pytest.mark.parametrize("smiles", [ALANINE, VALINE, NORVALINE])
    def test_amino_acids_are_X(self, smiles):
        """The guarantee this axis rests on: amino acids get X, every X pair
        scores 0, so an NRPS matrix built with this axis enabled is unchanged.

        Norvaline is the case that makes the up-front amino-acid guard
        necessary rather than decorative -- it contains exactly the saturated
        C-C-C-C(=O)O skeleton that the RED pattern matches."""
        assert get_reduction_state(read_smiles(smiles)) is ReductionState.X

    def test_the_four_states_are_distinct(self):
        """A pattern that is too permissive would quietly collapse states into
        one another; this fails loudly if that happens."""
        states = {get_reduction_state(read_smiles(s))
                  for s in (MALONYL_KETO, MALONYL_OH, MALONYL_ENE, MALONYL_RED)}
        assert len(states) == 4


class TestLoadTailoringScores:
    """Pure dictionary behaviour -- nothing guessed below."""

    SCORING = {"keto_keto": 1.5, "keto_oh": 0.0, "keto_red": -3.0, "x_x": 0.0}

    def test_builds_reduction_scores_keyed_by_the_enum(self):
        scores = load_tailoring_scores(self.SCORING, Modification.reduction)
        assert scores[ReductionState.KETO][ReductionState.KETO] == 1.5
        assert scores[ReductionState.KETO][ReductionState.RED] == -3.0
        assert scores[ReductionState.X][ReductionState.X] == 0.0

    def test_is_symmetric(self):
        """Each key is written in both directions, as the other two axes are,
        so the expanded matrix stays symmetric."""
        scores = load_tailoring_scores(self.SCORING, Modification.reduction)
        assert scores[ReductionState.RED][ReductionState.KETO] == -3.0
        assert scores[ReductionState.OH][ReductionState.KETO] == 0.0

    def test_rejects_an_unknown_state_name(self):
        with pytest.raises(KeyError):
            load_tailoring_scores({"keto_diol": 1.0}, Modification.reduction)


class TestConfig:
    """The shipped configs must stay untouched, and the new one must be a
    drop-in -- this is what lets the change be defended as additive."""

    CONFIG_DIR = Path(__file__).resolve().parents[1] / "src" / "natu" / "data" / "alignment_configurations"

    @pytest.mark.parametrize("name", ["ecfp", "featmorgan", "paras_based", "default", "match_mismatch"])
    def test_existing_configs_do_not_define_the_axis(self, name):
        path = self.CONFIG_DIR / f"{name}.yaml"
        if not path.exists():
            pytest.skip(f"{name}.yaml not present")
        config = yaml.safe_load(path.read_text())
        assert "reduction" not in config.get("tailoring", {})

    def test_pks_config_defines_every_state_pair(self):
        config = yaml.safe_load((self.CONFIG_DIR / "pks_featmorgan.yaml").read_text())
        scoring = config["tailoring"]["reduction"]["scoring"]
        states = ["keto", "oh", "ene", "red", "x"]
        expected = {f"{a}_{b}" for i, a in enumerate(states) for b in states[i:]}
        assert set(scoring) == expected

    def test_pks_config_leaves_non_polyketides_unscored(self):
        """Every pair involving X is 0, which is the whole basis for saying an
        NRPS alphabet is unaffected by enabling this axis."""
        config = yaml.safe_load((self.CONFIG_DIR / "pks_featmorgan.yaml").read_text())
        scoring = config["tailoring"]["reduction"]["scoring"]
        assert all(v == 0.0 for k, v in scoring.items() if "x" in k.split("_"))

    def test_pks_config_penalty_grows_with_step_distance(self):
        config = yaml.safe_load((self.CONFIG_DIR / "pks_featmorgan.yaml").read_text())
        s = config["tailoring"]["reduction"]["scoring"]
        assert s["keto_keto"] > s["keto_oh"] > s["keto_ene"] > s["keto_red"]
        assert s["oh_oh"] > s["oh_ene"] > s["oh_red"]


class TestDeclaredVariants:
    """The oxidation states are declared in the config rather than generated, and are
    attached as variants of the keto form rather than standing on their own.

    That second part is the one that matters. A variant inherits its parent's base
    score (expand_substitution_matrix.score_name), so every oxidation state of one
    extender unit starts from the same number and the difference between them comes
    purely from the scoring table. Listing them in the SMILES file used to build the
    base matrix instead would give each its own fingerprint score -- and the
    fingerprint ranks this axis inversely, which is what the axis exists to correct.
    """

    CONFIG_DIR = Path(__file__).resolve().parents[1] / "src" / "natu" / "data" / "alignment_configurations"

    @pytest.fixture
    def config(self) -> dict:
        return yaml.safe_load((self.CONFIG_DIR / "pks_featmorgan.yaml").read_text())

    def test_every_declaration_has_the_three_fields(self, config):
        for declaration in config["tailoring"]["reduction"]["variants"]:
            assert set(declaration) == {"parent", "name", "smiles"}
            assert declaration["smiles"].strip() == declaration["smiles"]
            assert " " not in declaration["smiles"]   # PIKAChU raises KeyError on a space

    def test_no_declared_name_is_also_a_parent(self, config):
        """A name that is both would end up in the base matrix AND as a variant of
        itself, which silently defeats the inheritance the axis depends on."""
        declarations = config["tailoring"]["reduction"]["variants"]
        parents = {d["parent"] for d in declarations}
        names = {d["name"] for d in declarations}
        assert not (parents & names)

    def test_declared_names_are_unique(self, config):
        names = [d["name"] for d in config["tailoring"]["reduction"]["variants"]]
        assert len(names) == len(set(names))

    def test_compute_variants_emits_the_declared_forms(self, config):
        """VERIFICATION STATUS: chemistry, so not confirmed by a run -- see the module
        docstring."""
        collection = compute_variants("malonyl-CoA", MALONYL_KETO, config["tailoring"])
        produced = {v.name for v in collection.variants}
        assert "hydroxy-malonyl-CoA" in produced
        assert "reduced malonyl-CoA" in produced

    def test_declared_forms_point_at_their_parent(self, config):
        """VERIFICATION STATUS: chemistry, so not confirmed by a run."""
        collection = compute_variants("malonyl-CoA", MALONYL_KETO, config["tailoring"])
        for variant in collection.variants:
            if variant.name == "reduced malonyl-CoA":
                assert variant.base is not None
                assert variant.base.name == "malonyl-CoA"
                assert variant.reduction is ReductionState.RED
                assert Modification.reduction in variant.modifications
                break
        else:
            pytest.fail("reduced malonyl-CoA was not produced")

    def test_a_substrate_with_no_declarations_is_untouched(self, config):
        """VERIFICATION STATUS: chemistry, so not confirmed by a run."""
        collection = compute_variants("acetyl-CoA", "CC(=O)O", config["tailoring"])
        assert all(Modification.reduction not in v.modifications for v in collection.variants)


class TestReductionVariantsFile:
    """The twelve declarations moved out of the YAML into a TSV.

    VERIFICATION STATUS: every assertion here was checked by calling
    get_reduction_variants and its two helpers directly, against the real packaged TSV
    and against deliberately malformed files. They touch only parsing and path lookup,
    so they need no PIKAChU and no built matrix. The checking was done by importing
    those three functions on their own, because this module imports PIKAChU at the top
    and PIKAChU was not installed where they were written -- so the assertions are
    confirmed, but this file has not been run end to end by pytest.
    """

    DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "natu" / "data" / "structures"
    CONFIG_DIR = Path(__file__).resolve().parents[1] / "src" / "natu" / "data" / "alignment_configurations"

    def test_packaged_file_is_found_by_bare_filename(self):
        """A bare name resolves against natu/data/structures, the way smiles.tsv does."""
        declarations = get_reduction_variants(
            {"variants_file": "pks_reduction_variants.tsv"})
        assert len(declarations) == 12
        assert set(declarations[0]) == {"parent", "name", "smiles", "state"}

    def test_config_points_at_the_file_and_declares_nothing_inline(self):
        config = yaml.safe_load((self.CONFIG_DIR / "pks_featmorgan.yaml").read_text())
        reduction = config["tailoring"]["reduction"]
        assert reduction["variants_file"] == "pks_reduction_variants.tsv"
        assert "variants" not in reduction

    def test_every_parent_has_all_three_other_states(self):
        """A missing row would silently drop one oxidation state from the alphabet,
        with no error anywhere -- the matrix would just be one column short."""
        declarations = get_reduction_variants(
            {"variants_file": "pks_reduction_variants.tsv"})
        by_parent: dict[str, set[str]] = {}
        for declaration in declarations:
            by_parent.setdefault(declaration["parent"], set()).add(declaration["state"])
        assert by_parent == {parent: {"oh", "ene", "red"} for parent in by_parent}
        assert len(by_parent) == 4

    def test_declared_names_are_unique(self):
        declarations = get_reduction_variants(
            {"variants_file": "pks_reduction_variants.tsv"})
        names = [declaration["name"] for declaration in declarations]
        assert len(set(names)) == len(names)

    def test_states_are_spelled_the_way_the_enum_expects(self):
        """resolve_reduction_state does ReductionState[declared.upper()], so a typo
        here is a KeyError at load time rather than a wrong score."""
        declarations = get_reduction_variants(
            {"variants_file": "pks_reduction_variants.tsv"})
        for declaration in declarations:
            assert ReductionState[declaration["state"].upper()]

    def test_inline_declarations_still_work(self):
        """Kept so an existing configuration is not broken by this change."""
        inline = [{"parent": "p", "name": "n", "smiles": "CC(=O)O", "state": "keto"}]
        assert get_reduction_variants({"variants": inline}) == tuple(inline)

    def test_no_declarations_at_all_is_not_an_error(self):
        """Every shipped NRPS config has no reduction block; that must stay a no-op."""
        assert get_reduction_variants({}) == ()

    def test_setting_both_sources_is_refused(self):
        """A half-finished migration that quietly used one of the two would be very
        hard to notice, so it fails instead."""
        inline = [{"parent": "p", "name": "n", "smiles": "CC(=O)O", "state": "keto"}]
        with pytest.raises(ValueError, match="both"):
            get_reduction_variants({"variants": inline,
                                    "variants_file": "pks_reduction_variants.tsv"})

    def test_a_missing_file_names_the_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="does-not-exist.tsv"):
            get_reduction_variants({"variants_file": "does-not-exist.tsv"})

    @pytest.mark.parametrize("contents,match", [
        ("parent\tname\tsmiles\n", "header"),
        ("parent\tname\tsmiles\tstate\nx\ty\n", "tab-separated"),
        ("parent\tname\tsmiles\tstate\n", "no variant rows"),
    ])
    def test_a_malformed_file_is_refused(self, tmp_path, contents, match):
        path = tmp_path / f"bad-{abs(hash(contents))}.tsv"
        path.write_text(contents)
        with pytest.raises(ValueError, match=match):
            get_reduction_variants({"variants_file": str(path)})

    def test_comments_and_blank_lines_are_skipped(self, tmp_path):
        path = tmp_path / "commented.tsv"
        path.write_text("# a comment\n\n"
                        "parent\tname\tsmiles\tstate\n"
                        "# another\n"
                        "malonyl-CoA\tx\tCCCCC(=O)O\tred\n")
        assert len(get_reduction_variants({"variants_file": str(path)})) == 1
