import glob
import json
import os
import shutil
import subprocess
from typing import List, Optional, Tuple
import logging
from Bio import PDB

from .utils import get_container_cmd, run_container_safely


def run_rfdiffusion_denovo(
    *,
    logger: logging.Logger,
    runner_type: str,
    target_gpu_uuid: Optional[str],
    rf_image: str,
    input_dir: str,
    rf_output_dir: str,
    lab_rf_models: str,
    rf_input_name: str,
    rf_design_name: str,
    rf_contigs: str,
    ppi_hot_spots: str,
    current_counter: int,
    num_designs: int,
) -> Tuple[List[str], int]:
    logger.info("Generating %s de novo designs", num_designs)
    os.makedirs(rf_output_dir, exist_ok=True)

    temp_prefix = f"temp_denovo_{current_counter}"
    container_name = f"RF_Denovo_{current_counter}"

    mounts = [(input_dir, "/input"), (rf_output_dir, "/output"), (lab_rf_models, "/models")]
    inner_cmd = [
        "python", "scripts/run_inference.py",
        f"inference.output_prefix=/output/{temp_prefix}",
        "inference.model_directory_path=/models",
        f"inference.input_pdb=/input/{rf_input_name}",
        f"inference.num_designs={num_designs}",
        f"contigmap.contigs={rf_contigs}",
        f"ppi.hotspot_res={ppi_hot_spots}",
        "denoiser.noise_scale_ca=0",
        "denoiser.noise_scale_frame=0",
    ]

    cmd = get_container_cmd(
        runner_type=runner_type,
        image=rf_image,
        mounts=mounts,
        inner_cmd=inner_cmd,
        container_name=container_name,
        target_gpu_uuid=target_gpu_uuid,
    )

    try:
        run_container_safely(logger=logger, runner_type=runner_type, cmd=cmd, container_name=container_name)
    except subprocess.CalledProcessError:
        return [], current_counter

    new_files: List[str] = []
    for i in range(num_designs):
        original = os.path.join(rf_output_dir, f"{temp_prefix}_{i}.pdb")
        #renaming files should be moved to file watcher , because we want to use asynchrounous 
        #execution and give the ai message imediately after starting the container
        if os.path.exists(original): 
            new_name = f"{rf_design_name}_{current_counter}.pdb"
            final_path = os.path.join(rf_output_dir, new_name)
            os.rename(original, final_path)
            new_files.append(final_path)
            current_counter += 1
        # move to file watcher 

    logger.info("Generated %s new de novo backbones.", len(new_files))
    return new_files, current_counter


def run_rfdiffusion_iterative(
    *,
    logger: logging.Logger,
    runner_type: str,
    target_gpu_uuid: Optional[str],
    rf_image: str,
    input_dir: str,
    rf_output_dir: str,
    lab_rf_models: str,
    rf_target_contigs: str,
    rf_design_name: str,
    input_pdb_list: List[str],
    current_counter: int,
    designs_per_input: int,
    noise: Optional[int] = None,
) -> Tuple[List[str], int]:
    logger.info("Batch Diffusion: Processing queue of %s seeds", len(input_pdb_list))
    all_designs_in_iteration: List[str] = []

    while input_pdb_list:
        input_pdb = input_pdb_list.pop(0)
        input_filename = os.path.basename(input_pdb)
        logger.info("Processing: %s, remaining: %s", input_filename, len(input_pdb_list))

        try:
            parser = PDB.PDBParser(QUIET=True)
            structure = parser.get_structure("temp", input_pdb)
            chains = list(structure.get_chains())
            binder_chain = chains[1]
            len_binder = len(list(binder_chain.get_residues()))
            dynamic_contig = f"[{rf_target_contigs} {len_binder}-{len_binder}/0]"
        except Exception:
            logger.exception("Error analyzing structure for %s", input_filename)
            continue

        temp_prefix = "temp_batch"
        container_name = f"RF_Iter_{current_counter}"

        mounts = [(input_dir, "/input"), (rf_output_dir, "/output"), (lab_rf_models, "/models")]
        inner_cmd = [
            "python", "scripts/run_inference.py",
            f"inference.output_prefix=/output/{temp_prefix}",
            "inference.model_directory_path=/models",
            f"inference.input_pdb=/input/{input_filename}",
            f"diffuser.partial_T={noise}",
            f"inference.num_designs={designs_per_input}",
            f"contigmap.contigs={dynamic_contig}",
            "denoiser.noise_scale_ca=0",
            "denoiser.noise_scale_frame=0",
        ]

        cmd = get_container_cmd(
            runner_type=runner_type,
            image=rf_image,
            mounts=mounts,
            inner_cmd=inner_cmd,
            container_name=container_name,
            target_gpu_uuid=target_gpu_uuid,
        )

        try:
            run_container_safely(logger=logger, runner_type=runner_type, cmd=cmd, container_name=container_name)
        except subprocess.CalledProcessError:
            continue

        for i in range(designs_per_input):
            original = os.path.join(rf_output_dir, f"{temp_prefix}_{i}.pdb")
            if os.path.exists(original):
                new_name = f"{rf_design_name}_{current_counter}.pdb"
                final_path = os.path.join(rf_output_dir, new_name)
                os.rename(original, final_path)
                all_designs_in_iteration.append(final_path)
                current_counter += 1

    logger.info("Batch complete. Generated %s new designs.", len(all_designs_in_iteration))
    return all_designs_in_iteration, current_counter


def run_mpnn_iterative(
    *,
    logger: logging.Logger,
    mpnn_env: str,
    mpnn_home: str,
    mpnn_output_dir: str,
    mpnn_temperature,
    mpnn_model_type,
    mpnn_batch_size,
    mpnn_num_batches,
    mpnn_file_ending,
    mpnn_chain,
    files_to_mpnn: List[str],
) -> List[str]:
    logger.info("Running ProteinMPNN on %s files", len(files_to_mpnn))
    os.makedirs(mpnn_output_dir, exist_ok=True)

    files_for_json: List[str] = []

    for pdb_path in files_to_mpnn:
        filename = os.path.basename(pdb_path)
        cmd = [
            "conda", "run", "-n", mpnn_env,
            "python", "run.py",
            "--pdb_path", pdb_path,
            "--out_folder", mpnn_output_dir,
            "--temperature", str(mpnn_temperature),
            "--model_type", str(mpnn_model_type),
            "--batch_size", str(mpnn_batch_size),
            "--number_of_batches", str(mpnn_num_batches),
            "--file_ending", str(mpnn_file_ending),
            "--chains_to_design", str(mpnn_chain),
        ]

        try:
            subprocess.run(cmd, check=True, cwd=mpnn_home, capture_output=True)
        except subprocess.CalledProcessError as e:
            logger.error("MPNN failed on %s", filename)
            if e.stderr:
                logger.error(e.stderr.decode(errors="replace"))
            continue

        base_name = os.path.splitext(filename)[0]
        fasta_name = f"{base_name}_seq.fa"
        final_path = os.path.join(mpnn_output_dir, "seqs", fasta_name)

        if os.path.exists(final_path):
            files_for_json.append(final_path)
        else:
            logger.warning("Expected output %s not found.", fasta_name)

    logger.info("ProteinMPNN generated %s sequence files.", len(files_for_json))
    return files_for_json


def run_af3_iterative(
    *,
    logger: logging.Logger,
    runner_type: str,
    target_gpu_uuid: Optional[str],
    af3_image: str,
    af3_output_dir: str,
    lab_af3_models: str,
    lab_af3_db: str,
    files_for_af3: List[str],
) -> List[str]:
    logger.info("Running AlphaFold 3 on %s designs", len(files_for_af3))
    os.makedirs(af3_output_dir, exist_ok=True)

    files_for_filtering: List[str] = []

    for file_full_path in files_for_af3:
        file_name = os.path.basename(file_full_path)
        job_name = os.path.splitext(file_name)[0]

        container_input_path = "/input/job.json"
        container_name = f"AF3_{job_name}"
        mounts = [
            (file_full_path, container_input_path),
            (af3_output_dir, "/output"),
            (lab_af3_models, "/models"),
            (lab_af3_db, "/public_databases"),
        ]
        inner_cmd = [
            "python", "run_alphafold.py",
            f"--json_path={container_input_path}",
            "--model_dir=/models",
            "--output_dir=/output",
            "--db_dir=/public_databases",
        ]

        cmd = get_container_cmd(
            runner_type=runner_type,
            image=af3_image,
            mounts=mounts,
            inner_cmd=inner_cmd,
            container_name=container_name,
            target_gpu_uuid=target_gpu_uuid,
        )

        try:
            run_container_safely(logger=logger, runner_type=runner_type, cmd=cmd, container_name=container_name)
            result_dir = os.path.join(af3_output_dir, job_name)
            if os.path.exists(result_dir):
                files_for_filtering.append(result_dir)
        except subprocess.CalledProcessError:
            logger.error("AF3 failed: %s", job_name)
            continue

    return files_for_filtering


def filter_results_evolutionary(
    *,
    logger: logging.Logger,
    files_for_filtering: List[str],
    target_dir: str,
    parent_score: Optional[float] = None,
    parent_pae: Optional[float] = None,
) -> List[dict]:
    logger.info("Filtering %s AlphaFold 3 results", len(files_for_filtering))
    os.makedirs(target_dir, exist_ok=True)

    new_seeds: List[dict] = []
    if parent_score is None:
        iptm_threshold = 0.8
        pae_threshold = 5.0
    else:
        iptm_threshold = parent_score
        pae_threshold = parent_pae

    for design_path in files_for_filtering:
        if not os.path.isdir(design_path):
            continue

        folder_name = os.path.basename(design_path)
        summary_file = f"{folder_name}_summary_confidences.json"
        summary_path = os.path.join(design_path, summary_file)

        if not os.path.exists(summary_path):
            logger.warning("No JSON found in %s", design_path)
            continue

        try:
            with open(summary_path, "r") as f:
                json_data = json.load(f)

            iptm = json_data.get("iptm", 0)
            ptm = json_data.get("ptm", 0)
            has_clash = json_data.get("has_clash", 1.0)
            pae_matrix = json_data.get("chain_pair_pae_min", [])
        except Exception as e:
            logger.error("Error reading metrics: %s", e)
            continue

        # PAE check (expects 2x2)
        if len(pae_matrix) != 2:
            logger.info("%s skipped: not 2 chains", folder_name)
            continue

        pae_ab = pae_matrix[0][1]
        pae_ba = pae_matrix[1][0]
        final_pae = max(pae_ab, pae_ba)

        pae_ok = final_pae < pae_threshold and pae_ba < pae_threshold
        if not pae_ok:
            logger.warning("%s failed PAE: %s / %s", folder_name, pae_ab, pae_ba)
            continue

        if iptm > iptm_threshold and ptm > 0.7 and has_clash == 0.0:
            cif_file = next((f for f in os.listdir(design_path) if f.endswith(".cif")), None)
            if not cif_file:
                logger.warning("Winner found but CIF missing in %s", design_path)
                continue

            src_cif = os.path.join(design_path, cif_file)
            new_name_base = f"{iptm:.2f}_ipTM_{folder_name}"
            dst_cif = os.path.join(target_dir, f"{new_name_base}.cif")
            dst_json = os.path.join(target_dir, f"{new_name_base}.json")

            shutil.copy(src_cif, dst_cif)
            shutil.copy(summary_path, dst_json)

            new_seeds.append({"path": dst_cif, "iptm": iptm, "pae": final_pae})
            logger.info("Winner saved: %s", new_name_base)
        else:
            logger.info("%s did not meet filtering criteria.", folder_name)

    return new_seeds