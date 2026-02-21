import json
import os
import re
from typing import List, Dict, Optional
import logging
from Bio import PDB


def cif_to_pdb(
    *,
    candidates_list: List[Dict],
    input_dir: str,
    rf_target_contigs: str,
    logger: logging.Logger,
) -> List[str]:
    os.makedirs(input_dir, exist_ok=True)
    converted_pdbs: List[str] = []

    class BackboneSelect(PDB.Select):
        def accept_atom(self, atom):
            return atom.get_name() in ["N", "CA", "C", "O"]

    m = re.match(r"^[A-Z](\d+)-\d+$", str(rf_target_contigs).strip())
    if not m:
        raise ValueError(f"rf_target_contigs must look like 'A39-150'. Got: {rf_target_contigs!r}")
    start_number = int(m.group(1))
    currently_residue_number = start_number

    for candidate in candidates_list:
        cif_path = candidate["path"]
        pdb_filename = os.path.basename(cif_path).replace(".cif", ".pdb")
        pdb_path = os.path.join(input_dir, pdb_filename)

        try:
            parser = PDB.MMCIFParser(QUIET=True)
            structure = parser.get_structure("cif_file", cif_path)

            for model in structure:
                chains = list(model.get_chains())
                if not chains:
                    raise ValueError(f"No chains found in CIF: {cif_path}")

                first_chain = chains[0]
                for residue in first_chain:
                    if residue.id[0] != " ":
                        continue
                    residue.id = (" ", currently_residue_number, " ")
                    currently_residue_number += 1

            io = PDB.PDBIO()
            io.set_structure(structure)
            io.save(pdb_path, select=BackboneSelect())

            logger.info("Converted CIF to PDB: %s -> %s", cif_path, pdb_path)
            converted_pdbs.append(pdb_path)

        except Exception:
            logger.exception("Failed to convert CIF -> PDB: %s", cif_path)

    logger.info("Preparation complete: %s structures for partial diffusion", len(converted_pdbs))
    return converted_pdbs


def create_af3_json_iterative(
    *,
    files_for_json: List[str],
    af3_json_dir: str,
    logger: logging.Logger,
    chain_letters: Optional[List[str]] = None,
) -> List[str]:
    logger.info("Creating AlphaFold 3 files for %s sequences", len(files_for_json))
    os.makedirs(af3_json_dir, exist_ok=True)

    chain_letters = chain_letters or ["A", "B", "C", "D", "E"]
    files_for_af3: List[str] = []
    count = 0

    for fasta_path in files_for_json:
        with open(fasta_path, "r") as f:
            lines = f.readlines()

        current_name = None

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if "id=" not in line:
                    current_name = None
                    continue

                parts = line[1:].split(",")
                base_name = parts[0]
                seq_id_tag = [p for p in parts if "id=" in p]
                seq_id = seq_id_tag[0].split("=")[1].strip()
                current_name = f"{base_name}_id_{seq_id}"

            else:
                if not current_name:
                    continue

                seq_parts = line.split(":")
                af3_sequences = []
                for i, seq_part in enumerate(seq_parts):
                    if i >= len(chain_letters):
                        break
                    af3_sequences.append(
                        {"protein": {"id": chain_letters[i], "sequence": seq_part.strip()}}
                    )

                job = {
                    "name": current_name,
                    "modelSeeds": [1],
                    "sequences": af3_sequences,
                    "dialect": "alphafold3",
                    "version": 1,
                }

                json_filename = f"{current_name}.json"
                json_path = os.path.join(af3_json_dir, json_filename)

                with open(json_path, "w") as out_f:
                    json.dump(job, out_f, indent=2)

                if os.path.exists(json_path):
                    files_for_af3.append(json_path)
                else:
                    logger.warning("Failed to write %s", json_path)

                count += 1
                current_name = None

    logger.info("Created %s JSON input files.", count)
    return files_for_af3