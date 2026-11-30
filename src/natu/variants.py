"""Module for calculating structure variant data for expanding the substitution matrix"""

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from typing import Any, Optional
import logging

from pikachu.reactions.functional_groups import GroupDefiner, find_atoms, combine_structures
from pikachu.chem.structure import Structure
from pikachu.chem.atom import Atom
from pikachu.general import read_smiles
from pikachu.general import structure_to_smiles

# Determines L and D stereochemistry
ALPHA_CARBON_L_AMINO_ACID = GroupDefiner("alpha-carbon L-amino acid", "N[C@@H](C)C(=O)O", 1)
ALPHA_CARBON_D_AMINO_ACID = GroupDefiner("alpha-carbon D-amino acid", "N[C@H](C)C(=O)O", 1)

# Used to determine if beta-carbon is chiral
BETA_CARBON = GroupDefiner("Beta-carbon", "NC(C)C(=O)O", 2)

N_AMINO_ACID = GroupDefiner("Nitrogen atom amino acid", "NCC(=O)O", 0)

B_N_AMINO_ACID = GroupDefiner("Nitrogen atom beta amino acid", "NCCC(=O)O", 0) # Example: branched aspartic acid
G_N_AMINO_ACID = GroupDefiner("Nitrogen atom beta amino acid", "NCCCC(=O)O", 0) # Example: branched glutamic acid

# Reduction state of the beta-carbon of a polyketide extension unit.
# The alphabet may be written with a free acid or a thioester at C1, so each state
# has both forms. Index 1 is the beta-carbon in every pattern.
BETA_KETO_ACID = GroupDefiner("beta-keto polyketide unit", "CC(=O)CC(=O)O", 1)
BETA_KETO_THIOESTER = GroupDefiner("beta-keto polyketide unit, thioester", "CC(=O)CC(=O)SC", 1)
BETA_HYDROXY_ACID = GroupDefiner("beta-hydroxy polyketide unit", "CC(O)CC(=O)O", 1)
BETA_HYDROXY_THIOESTER = GroupDefiner("beta-hydroxy polyketide unit, thioester", "CC(O)CC(=O)SC", 1)
BETA_ENE_ACID = GroupDefiner("alpha,beta-unsaturated polyketide unit", "CC=CC(=O)O", 1)
BETA_ENE_THIOESTER = GroupDefiner("alpha,beta-unsaturated polyketide unit, thioester", "CC=CC(=O)SC", 1)
BETA_RED_ACID = GroupDefiner("fully reduced polyketide unit", "CCCC(=O)O", 1)
BETA_RED_THIOESTER = GroupDefiner("fully reduced polyketide unit, thioester", "CCCC(=O)SC", 1)

logger = logging.getLogger(__name__)

class Modification(Enum):
    """
    Enum for storing substrate modifications
    """
    chirality = 1
    n_methylation = 2
    reduction = 3


class Chirality(Enum):
    """
    Enum for storing substrate chirality
    """
    L = 1
    D = 2
    X = 3


class NMethylation(Enum):
    """
    Enum for storing substrate N-methylation
    """
    Y = 1
    N = 2
    X = 3


class ReductionState(Enum):
    """
    Enum for storing the reduction state of the beta-carbon of a polyketide unit

    KETO -> OH -> ENE -> RED is the order in which KR, DH and ER act, so the
    distance between two states is the number of enzymatic steps between them.
    X is for anything that is not a polyketide extension unit, including every
    amino acid: scoring pairs involving X are 0 in every shipped configuration,
    so NRPS matrices are unaffected.
    """
    KETO = 1
    OH = 2
    ENE = 3
    RED = 4
    X = 5


@dataclass
class Variant:
    """
    Class for storing structure variant data
    """
    name: str
    smiles: str
    structure: Structure
    base: "Variant | None"
    chirality: Chirality
    n_methylation: NMethylation
    modifications: list[Modification]
    reduction: ReductionState = ReductionState.X


#Taken from RAIChU
def epimerization(chiral_centre: Atom) -> None:
    """
    Change chirality at given atom

    :param chiral_centre: PIKAChU Atom object
    """
    new_chirality = None
    if chiral_centre.chiral == 'clockwise':
        new_chirality = 'counterclockwise'
    elif chiral_centre.chiral == 'counterclockwise':
        new_chirality = 'clockwise'

    chiral_centre.chiral = new_chirality

# Taken from RAIChU
def methylation(target_atom, structure) -> Structure:
    """
    Methylate structure at given atom

    :param target_atom: PIKAChU Atom object
    :param structure: PIKAChU Structure object
    :return: methylated structure
    """

    methyl_group = read_smiles('C')
    carbon = methyl_group.atoms[0]
    hydrogen_1 = methyl_group.atoms[1]
    bond_1 = carbon.get_bond(hydrogen_1)

    hydrogen_2 = target_atom.get_neighbour('H')

    if not hydrogen_2:
        raise Exception("Can't methylate this atom!")

    bond_2 = target_atom.get_bond(hydrogen_2)

    methylated_structure = combine_structures([structure, methyl_group])

    methylated_structure.break_bond(bond_1)
    methylated_structure.break_bond(bond_2)

    methylated_structure.make_bond(carbon, target_atom, methylated_structure.find_next_bond_nr())
    methylated_structure.make_bond(hydrogen_1, hydrogen_2, methylated_structure.find_next_bond_nr())

    structures = methylated_structure.split_disconnected_structures()

    for s in structures:
        if carbon.nr in s.atoms:
            return s

    else:
        raise ValueError("Cannot methylate this atom!")

def parse_smiles(smiles_file: Path) -> dict[str, str]:
    """
    Return dictionary of molecule names to Structure objects

    :param smiles_file: tabular file (with header) with molecule names in column 1 and SMILES in column 2
    :return: dictionary of molecule names to Structure objects
    """
    smiles_lookup: dict[str, str] = {}
    with smiles_file.open('r') as smiles_data:
        smiles_data.readline()
        for line in smiles_data:
            line = line.strip()
            if line:
                name, smiles = line.split('\t')
                smiles_lookup[name] = smiles
    return smiles_lookup

def get_d_structure(structure: Structure) -> Structure | None:
    """
    Return D-enantiomer if structure is L-amino acid; None otherwise

    :param structure: PIKAChU Structure object
    :return: PIKAChU Structure object of D-enantiomer if structure is L-amino acid, None otherwise
    """
    structure = structure.deepcopy()
    c1_atoms_aa = find_atoms(ALPHA_CARBON_L_AMINO_ACID, structure)

    if not c1_atoms_aa:
        return None
    elif len(c1_atoms_aa) == 1:
        epimerization(c1_atoms_aa[0])
        return structure
    else:
        logger.debug(f"More than one chiral centre found")
        return None


def get_nme_structure(structure: Structure) -> Structure | None:
    """Return N-methylated structure if structure is amino acid and can be methylated at N; None otherwise

    :param structure: PIKAChU Structure object
    :return: PIKAChU Structure object of N-methylated if structure is amino acid, None otherwise
    """
    structure = structure.deepcopy()

    n_atoms_aa = find_atoms(N_AMINO_ACID, structure)
    if not n_atoms_aa:
        n_atoms_aa = find_atoms(B_N_AMINO_ACID, structure)

    if not n_atoms_aa:
        return None

    elif len(n_atoms_aa) == 1:

        n_atom = n_atoms_aa[0]
        if not n_atom.has_neighbour('H'):
            return None
        else:
            structure = methylation(n_atom, structure)
            return structure
    else:
        logger.debug("More than one methylation site found")
        return None


def get_reduction_state(structure: Structure) -> ReductionState:
    """Return the reduction state of the beta-carbon of a polyketide extension unit

    This CLASSIFIES; it does not generate. Unlike the D- and N-methylated forms, the
    four reduction states already exist as separate entries in the SMILES table, so
    all this has to do is label each one.

    Patterns are tried most specific first. A saturated C-C-C-C(=O)X chain is a
    subgraph of all the other states, so RED has to be tested last or it would
    swallow them.

    Amino acids are rejected up front: a chain such as norvaline contains the same
    saturated carbon skeleton and would otherwise be labelled RED, which would change
    the score of NRPS pairs. Note that this guard does NOT cover Norine's fatty-acid
    and hydroxy-acid starter units - octanoic acid and friends will be classified.
    That is harmless while this axis is used for a PKS-only alphabet, but review the
    labels before enabling it on an alphabet that mixes in those monomers.

    :param structure: PIKAChU Structure object
    :return: reduction state, or ReductionState.X if this is not a polyketide unit
    """
    if find_atoms(N_AMINO_ACID, structure) or find_atoms(B_N_AMINO_ACID, structure):
        return ReductionState.X

    for state, patterns in ((ReductionState.KETO, (BETA_KETO_ACID, BETA_KETO_THIOESTER)),
                            (ReductionState.OH, (BETA_HYDROXY_ACID, BETA_HYDROXY_THIOESTER)),
                            (ReductionState.ENE, (BETA_ENE_ACID, BETA_ENE_THIOESTER)),
                            (ReductionState.RED, (BETA_RED_ACID, BETA_RED_THIOESTER))):
        for pattern in patterns:
            if find_atoms(pattern, structure):
                return state

    return ReductionState.X


REDUCTION_VARIANT_COLUMNS = ("parent", "name", "smiles", "state")


@lru_cache(maxsize=None)
def _read_reduction_variants(path: str) -> tuple[dict[str, str], ...]:
    """Parse a reduction-variants TSV into the same shape the inline configuration uses

    Cached on the path: compute_variants is called once per substrate, and every call
    would otherwise re-read and re-parse the whole file.

    :param path: path as written in the configuration
    :return: tuple of declaration dicts, keys as in REDUCTION_VARIANT_COLUMNS
    """
    text = _open_reduction_variants(path)

    declarations = []
    header_seen = False
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if not header_seen:
            header_seen = True
            if tuple(f.strip() for f in fields) != REDUCTION_VARIANT_COLUMNS:
                raise ValueError(
                    f"{path}: header must be {chr(9).join(REDUCTION_VARIANT_COLUMNS)}, "
                    f"got {chr(9).join(fields)}")
            continue
        if len(fields) != len(REDUCTION_VARIANT_COLUMNS):
            raise ValueError(f"{path}, line {number}: expected "
                             f"{len(REDUCTION_VARIANT_COLUMNS)} tab-separated fields, "
                             f"got {len(fields)}")
        declarations.append(dict(zip(REDUCTION_VARIANT_COLUMNS, fields)))

    if not declarations:
        raise ValueError(f"{path}: no variant rows found")

    return tuple(declarations)


def _open_reduction_variants(path: str) -> str:
    """Read a reduction-variants file, looking in the package data as a fallback

    A bare filename refers to a file shipped in natu/data/structures, the way
    smiles.tsv and the *_variants.tsv files are. A path that exists relative to the
    working directory, or an absolute one, is used as given -- so a file being worked
    on outside the repository does not have to be installed first.

    :param path: path as written in the configuration
    :return: file contents
    """
    candidate = Path(path)
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")

    try:
        resource = files("natu.data.structures").joinpath(path)
        if resource.is_file():
            return resource.read_text(encoding="utf-8")
    except (ModuleNotFoundError, FileNotFoundError, NotADirectoryError):
        # The package data is not importable -- running these functions outside an
        # installed natu, for instance. Not a reason to hide which file was missing.
        pass

    raise FileNotFoundError(
        f"reduction variants file {path!r} not found, either as a path or in "
        f"natu/data/structures")


def get_reduction_variants(reduction_config: dict[str, Any]) -> tuple[dict[str, str], ...]:
    """Return the declared reduction variants, from a file or from the configuration

    Two ways of declaring the same thing, because a dozen SMILES strings nested in YAML
    are awkward to diff and awkward to edit. 'variants_file' is the one to use;
    'variants' is kept so an existing configuration keeps working.

    Setting both raises rather than picking one: a half-finished migration that silently
    used the file and ignored the inline block would be very hard to notice.

    :param reduction_config: 'reduction' section of the tailoring configuration
    :return: tuple of declaration dicts
    """
    inline = reduction_config.get("variants")
    path = reduction_config.get("variants_file")

    if inline and path:
        raise ValueError("reduction configuration sets both 'variants' and "
                         "'variants_file'; use one or the other")
    if path:
        return _read_reduction_variants(path)
    return tuple(inline or ())


def resolve_reduction_state(name: str, structure: Structure,
                            declared: str | None) -> ReductionState:
    """Reduction state of a substrate: declared if given, classified otherwise

    The declared value wins. get_reduction_state matches SMILES patterns that have to
    assume a particular way of writing the fragment -- how long the chain-side cap is,
    whether C1 is a free acid or a thioester -- so it breaks whenever that convention is
    revised, and revising it is a normal part of this work. A state written down in the
    configuration does not break.

    The classifier is still run when a state is declared, as a cross-check: if the two
    disagree, the declaration is used and the disagreement is logged, which is what
    catches a typo in the configuration while the patterns still match.

    :param name: substrate name, for the log message
    :param structure: PIKAChU Structure object
    :param declared: state name from the configuration, or None
    :return: reduction state
    """
    classified = get_reduction_state(structure)

    if declared is None:
        return classified

    state = ReductionState[declared.upper()]
    if classified is not ReductionState.X and classified is not state:
        logger.warning(f"{name}: configuration declares reduction state {state.name} but the "
                       f"structure classifies as {classified.name}; using {state.name}")
    return state


def is_equivalent(structure_1: Structure, structure_2: Structure) -> bool:
    """ Return True if two structures are equivalent, False otherwise

    :param structure_1: PIKAChU Structure object
    :param structure_2: PIKAChU Structure object
    :return: True if two structures are equivalent, False otherwise"""
    if structure_1.find_substructures(structure_2) and structure_2.find_substructures(structure_1):
        return True
    return False

def substrates_from_matrix(matrix_file: str) -> list[str]:
    """Get substrate names from a substitution matrix file

    :param matrix_file: Path to substitution matrix file (see src.natu.data.substitution_matrices)
    :return: list of substrate names
    """
    with open(matrix_file, 'r') as matrix:
        header = matrix.readline()
        header = header.strip()
        substrates = header.split('\t')
        return substrates

class StructureCollection:
    """
    Class to store structure variants for a substrate
    """
    def __init__(self, base_structure: Variant, variants: list[Variant]):
        self.base_structure = base_structure
        self.variants = variants

    def get_variant_from_modifications(self, modifications: list[Modification]) -> Variant | None:
        for variant in self.variants:
            if set(variant.modifications) == set(modifications):
                return variant
        return None

    def write_variants(self, file_name: str) -> None:
        with open(file_name, "a") as f:
            variant_strings: list[str] = []
            f.write(f"{self.base_structure.name}\t{self.base_structure.smiles}\t")
            for modification in [[Modification.chirality], [Modification.n_methylation], [Modification.chirality, Modification.n_methylation]]:
                variant = self.get_variant_from_modifications(modification)
                if variant is None:
                    variant_strings.append("\t")
                else:
                    variant_strings.append(f"{variant.name}\t{variant.smiles}")

            f.write(f"{'\t'.join(variant_strings)}\n")

    def write_smiles(self, file_name: str) -> None:
        with open(file_name, "a") as f:
            f.write(f"{self.base_structure.name}\t{self.base_structure.smiles}\n")
            for variant in self.variants:
                f.write(f"{variant.name}\t{variant.smiles}\n")

def modify(name: str, exclusions: list[str]) -> bool:
    """Determine if a substrate is excluded from modification by the user

    :param name: name of the substrate
    :param exclusions: list of substrings that mark a substrate as excluded
    :return:
    """
    modify_substrate = True
    for exclusion in exclusions:
        if exclusion in name:
            modify_substrate = False
            break
    return modify_substrate

def has_chiral_beta_carbon(structure: Structure) -> bool:
    """Return True if the beta-carbon of the structure is chiral, False otherwise

    :param structure: PIKAChU Structure object
    :return: True if the beta-carbon of the structure is chiral, False otherwise
    """

    has_chiral = False

    structure = structure.deepcopy()
    beta_carbons = find_atoms(BETA_CARBON, structure)

    if beta_carbons:
        beta_carbon = beta_carbons[0]
        if beta_carbon.chiral:
            has_chiral = True

    return has_chiral


def get_variant_name(name: str,
                     structure: Structure,
                     tailoring_config: dict[str, Any],
                     modifications: list[Modification]) -> str:
    """Return a variant name based on a list of modifications on the base structure

    :param name: base name of the structure variant
    :param structure: PIKAChU Structure object of the variant
    :param tailoring_config: tailoring configuration
    :param modifications: list of modifications of the variant compared to the base structure
    :return: name of the variant
    """

    if Modification.n_methylation in modifications:
        n_methylation_config = tailoring_config.get("n_methylation", {})
        n_methylation_prefix = n_methylation_config["prefix"]
        name = n_methylation_prefix + name

    if Modification.chirality in modifications:
        chirality_config = tailoring_config.get("chirality", {})
        chirality_prefixes = chirality_config["nomenclature"]


        contained_chirality_prefixes = []
        for prefix in chirality_prefixes:
            if prefix is not None and prefix in name:
                contained_chirality_prefixes.append(prefix)
        if len(contained_chirality_prefixes) > 1:
            logger.debug(
                "More than one chirality prefix found in name. Choosing longest. Chirality prefix options can be found in the alignment configuration.yaml file.")
            existing_chirality_prefix = max(contained_chirality_prefixes, key=len)
        elif len(contained_chirality_prefixes) == 1:
            existing_chirality_prefix = contained_chirality_prefixes[0]
        else:
            existing_chirality_prefix = None

        allo_prefix = ""
        add_allo_prefix = True
        for excluded_substring in chirality_config["allo_exclusions"]:
            if excluded_substring in name:
                add_allo_prefix = False

        if has_chiral_beta_carbon(structure) and add_allo_prefix:
            if chirality_config["allo_prefix"] in name:
                name = name.replace(chirality_config["allo_prefix"], '')
            else:
                allo_prefix = chirality_config["allo_prefix"]

        if existing_chirality_prefix is not None:
            name = allo_prefix + name.replace(existing_chirality_prefix, chirality_prefixes[existing_chirality_prefix])
        else:
            name = chirality_prefixes[existing_chirality_prefix] + allo_prefix + name

    return name


def compute_variants(name: str, smiles: str, tailoring_config: dict[str, Any]) -> StructureCollection:
    """Return collection of structure variants for a substrate

    :param name: name of the base structure
    :param smiles: SMILES string of the base structure
    :param tailoring_config: Tailoring configuration

    :return: structure collection
    """
    chirality_config = tailoring_config.get("chirality", {})
    n_methylation_config = tailoring_config.get("n_methylation", {})

    chirality_exclusions = chirality_config["exclude"]
    n_methylation_exclusions = n_methylation_config["exclude"]

    # Optional: absent from every shipped configuration, so this is a no-op there.
    reduction_config = tailoring_config.get("reduction", {})
    reduction_exclusions = reduction_config.get("exclude", [])

    structure = read_smiles(smiles)
    d_structure = None
    nme_structure = None
    nme_d_structure = None

    if chirality_config["chirality_aware_scoring"]:
        d_structure = get_d_structure(structure)

    if n_methylation_config["n_methylation_aware_scoring"]:
        nme_structure = get_nme_structure(structure)

    reduction_state = ReductionState.X
    if reduction_config.get("reduction_aware_scoring") and modify(name, reduction_exclusions):
        reduction_state = resolve_reduction_state(
            name, structure, reduction_config.get("states", {}).get(name))

    base = Variant(name=name,
                   smiles=smiles,
                   structure=structure,
                   base=None,
                   chirality=Chirality.X,
                   n_methylation=NMethylation.X, modifications=[],
                   reduction=reduction_state)

    variants = []

    if nme_structure is not None and modify(name, n_methylation_exclusions):

        base.n_methylation = NMethylation.N
        modifications = [Modification.n_methylation]

        nme_name = get_variant_name(name, nme_structure, tailoring_config, modifications)

        variant = Variant(name=nme_name,
                          smiles=structure_to_smiles(nme_structure),
                          structure=nme_structure,
                          base=base,
                          chirality=Chirality.X,
                          n_methylation=NMethylation.Y,
                          modifications=[Modification.n_methylation],
                          reduction=base.reduction
                          )
        variants.append(variant)

    if d_structure is not None and modify(name, chirality_exclusions):
        base.chirality = Chirality.L
        modifications = [Modification.chirality]

        d_name = get_variant_name(name, d_structure, tailoring_config, modifications)

        variant = Variant(name=d_name,
                          smiles=structure_to_smiles(d_structure),
                          structure=d_structure,
                          base=base,
                          chirality=Chirality.D,
                          n_methylation=base.n_methylation,
                          modifications=[Modification.chirality],
                          reduction=base.reduction)

        variants.append(variant)
        if nme_structure is not None:
            nme_d_structure = get_nme_structure(d_structure)

    if nme_d_structure is not None:
        modifications = [Modification.chirality, Modification.n_methylation]
        nme_d_name = get_variant_name(name, nme_d_structure, tailoring_config, modifications)

        variant = Variant(name=nme_d_name,
                          smiles=structure_to_smiles(nme_d_structure),
                          structure=nme_d_structure,
                          base=base,
                          chirality=Chirality.D,
                          n_methylation=NMethylation.Y,
                          modifications=[Modification.chirality, Modification.n_methylation],
                          reduction=base.reduction)
        variants.append(variant)

    # Declared reduction variants.
    #
    # The oxidation states of a polyketide unit are NOT derived from the base structure
    # the way a D-enantiomer or an N-methylated form is -- reducing a ketone, dehydrating
    # an alcohol and hydrogenating an alkene would all need structure editing. They are
    # listed in the configuration instead, and each one becomes a variant of this
    # substrate.
    #
    # Being a variant rather than its own base entry is the entire point. In
    # expand_substitution_matrix, score_name() hands a variant its PARENT's base score,
    # so every reduction state of one extender unit starts from the same number and the
    # whole difference between them comes from the reduction scoring table. If these
    # forms sat in the base matrix in their own right they would each carry their own
    # fingerprint score -- and the fingerprint ranks this axis inversely, which is the
    # problem this axis exists to fix.
    for declaration in get_reduction_variants(reduction_config):
        if declaration["parent"] != name:
            continue
        variant_structure = read_smiles(declaration["smiles"])
        variants.append(Variant(name=declaration["name"],
                                smiles=declaration["smiles"],
                                structure=variant_structure,
                                base=base,
                                chirality=Chirality.X,
                                n_methylation=NMethylation.X,
                                modifications=[Modification.reduction],
                                reduction=resolve_reduction_state(declaration["name"],
                                                                  variant_structure,
                                                                  declaration.get("state"))))

    structure_collection = StructureCollection(base, variants)

    return structure_collection


def remove_equivalents(structure_collections: list[StructureCollection]) -> list[StructureCollection]:
    """Remove substrate entries that duplicate a variant already generated for another substrate

    For each pair of collections, checks in both directions whether one collection's computed
    variant structures (D-/N-methylated forms) are structurally equivalent
    to the other collection's base structure. When such a variant's name
    also matches that base structure's name exactly (e.g. someone listed
    "D-alanine" as its own substrate, even though it is already produced as
    a variant of "alanine"), the redundant "D-alanine" entry is dropped.
    Both directions are checked so that the result does not depend on the
    order of the SMILES file: "D-alanine" is dropped whether it is listed
    before or after "alanine".

    This check is name-based, not purely structure-based: two *base*
    structures that are structurally identical but carry different names
    (e.g. two synonyms for the same substrate) are only logged as a debug
    warning and are intentionally left in place, not deduplicated. Two
    entries sharing the exact same substrate name are treated as a genuine
    input error and raise ValueError rather than being silently resolved.

    :param structure_collections: list of structure collections
    :return: list of structure collections with redundant self-declared
        variant entries removed
    """

    structures_to_remove: list[str] = []
    for i, collection_1 in enumerate(structure_collections):
        base_structure_1 = collection_1.base_structure.structure
        for collection_2 in structure_collections[i + 1:]:
            base_structure_2 = collection_2.base_structure.structure
            if is_equivalent(base_structure_1, base_structure_2):
                logger.debug(
                    f"WARNING: Monomers {collection_1.base_structure.name} and {collection_2.base_structure.name} in SMILES list are structurally identical. If you do not want to keep both, please remove one of these from your SMILES file")
            if collection_1.base_structure.name == collection_2.base_structure.name:
                raise ValueError(f"Duplicate substrates found in SMILES input file: {collection_1.base_structure.name}. Please remove all duplicates.")

            # Compare each collection's base structure with the other's variants, so that a redundant entry is
            # found whichever of the two comes first in the SMILES file
            for base_structure, variants in ((collection_1.base_structure, collection_2.variants),
                                             (collection_2.base_structure, collection_1.variants)):
                for variant in variants:
                    if is_equivalent(base_structure.structure, variant.structure):
                        if base_structure.name == variant.name:
                            logger.debug(
                                f"WARNING: Structure variant of {variant.base.name} found in SMILES input file: {variant.name}. Substrate {variant.name} is treated as variant of {variant.base.name}.")
                            structures_to_remove.append(variant.name)
                        else:
                            logger.debug(f"WARNING: Structure variant of {variant.base.name}, {base_structure.name} found in SMILES input file with mismatching name: {variant.name}. If you do not want to keep both, please remove one of these from your SMILES file")

    filtered_structures: list[StructureCollection] = []

    for collection in structure_collections:
        if collection.base_structure.name not in structures_to_remove:
            filtered_structures.append(collection)

    return filtered_structures


def get_structure_variants(smiles_file: Path, tailoring_config: dict[str, Any], substrates: Optional[list[str]] = None) -> list[Variant]:
    """Get structure variants from SMILES file

    :param smiles_file: path to SMILES file
    :param tailoring_config: tailoring configuration
    :param substrates: list of substrates to include. If None, compute variants for all substrates
    :return: list of structure variants
    """
    structures = parse_smiles(smiles_file)
    if substrates is not None:
        filtered_structures = {}
        for substrate in substrates:
            filtered_structures[substrate] = structures[substrate]

        structures = filtered_structures

    structure_collections = []

    for name, smiles in structures.items():
        structure_collections.append(compute_variants(name, smiles, tailoring_config))

    structure_collections = remove_equivalents(structure_collections)
    variants: list[Variant] = []
    for collection in structure_collections:
        variants.append(collection.base_structure)
        for variant in collection.variants:
            variants.append(variant)

    return variants
