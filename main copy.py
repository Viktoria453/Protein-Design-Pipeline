import os
import glob
import yaml
import argparse
from src.utils import setup_logging
from src.bio_utils import cif_to_pdb, create_af3_json_iterative
from src.models_functions import (
    run_rfdiffusion_denovo, 
    run_mpnn_iterative, 
    run_af3_iterative, 
    filter_results_evolutionary, 
    run_rfdiffusion_iterative)




# COMMAND-LINE FLAGS 
parser = argparse.ArgumentParser(description="Protein Design Agent")
parser.add_argument("--config", type=str, required=True, help="Path to config_lab.yaml or config_firefly.yaml")
parser.add_argument(
    "--log_level", 
    type=str, 
    default=None, 
    help= "Define logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL. If not set, defaults to INFO."
)
parser.add_argument(
    "--log-file", 
    type=str,
    default = None,
    help = "Give the path or the name where the log file should be saved.Defaults to 'pipeline.log' in current directory."
)

args = parser.parse_args()

with open(args.config, 'r') as f:
    cfg = yaml.safe_load(f)



# --- CONFIGURATION ---

BASE_DIR = cfg['paths']['base_dir']
INPUT_DIR = cfg['paths']['input_dir']
RF_OUTPUT_DIR = cfg['paths']['output']['rf_diffusion']
MPNN_OUTPUT_DIR = cfg['paths']['output']['mpnn']
AF3_OUTPUT_DIR = cfg['paths']['output']['alphafold3']
AF3_JSON_DIR = cfg['paths']['output']['af3_json']
FINAL_DIR = cfg['paths']['output']['final_designs']
CYCLE1_DIR = cfg['paths']['output']['cycle_1']
CYCLE2_DIR = cfg['paths']['output']['cycle_2']
CYCLE3_DIR = cfg['paths']['output']['cycle_3']


# Map System & Models
TARGET_GPU_UUID = cfg['system']['gpu_device'] 
LAB_AF3_MODELS = cfg['paths']['external']['af3_models']
LAB_AF3_DB = cfg['paths']['external']['af3_db']
LAB_RF_MODELS = cfg['paths']['external']['rf_models']
MPNN_HOME = cfg['paths']['external']['mpnn_home']
RUNNER_TYPE = cfg['system']['runner_type']


# Map Images/Env
AF3_IMAGE = cfg['images']['alphafold3']
RF_IMAGE = cfg['images']['rfdiffusion']
MPNN_ENV = cfg['images']['mpnn_env']

# RFDiffusion Arguments
OUT_NAME = "input.pdb"
RF_DESIGN_NAME = cfg['parameters']['rfdiffusion']['design_name']
RF_INPUT_NAME = cfg['parameters']['rfdiffusion']['input_pdb']
RF_TARGET_CONTIGS = cfg['parameters']['rfdiffusion']['target_contigs']
RF_BINDER_LENGTH = cfg['parameters']['rfdiffusion']['binder_length']
PPI_HOT_SPOTS = cfg['parameters']['rfdiffusion']['hotspots']
MPNN_TEMP = cfg['parameters']['protein_mpnn']['temperature']
RF_CONTIGS = f"[{RF_TARGET_CONTIGS}/0 {RF_BINDER_LENGTH}]" 
RF_DENOVO_DESIGN_NUMBER = cfg['parameters']['rfdiffusion']['denovo_design_number']
PARTIAL_DESIGN_NUMBER = cfg['parameters']['rfdiffusion']['partial_design_number']
PARTIAL_DIFFUSION_NOISE_1 = cfg['parameters']['rfdiffusion']['partial_diffusion_noise_1']
PARTIAL_DIFFUSION_NOISE_2 = cfg['parameters']['rfdiffusion']['partial_diffusion_noise_2']
PARTIAL_DIFFUSION_NOISE_3 = cfg['parameters']['rfdiffusion']['partial_diffusion_noise_3']

# MPNN Arguments
MPNN_TEMPERATURE = cfg['parameters']['protein_mpnn']['temperature']      
MPNN_MODEL_TYPE = cfg['parameters']['protein_mpnn']['model_type']       
MPNN_BATCH_SIZE = cfg['parameters']['protein_mpnn']['batch_size']             
MPNN_NUM_BATCHES = cfg['parameters']['protein_mpnn']['num_batches']          
MPNN_FILE_ENDING = cfg['parameters']['protein_mpnn']['file_ending']    
MPNN_CHAIN = cfg['parameters']['protein_mpnn']['design_chain']    



logger = setup_logging(cfg, args.log_level, args.log_file)


       # --- MAIN EXECUTION ---
if __name__ == "__main__":
    logger.info("Starting de novo binder design: %s", RF_DESIGN_NAME)
    
    # 1. Setup Directories
    for d in [RF_OUTPUT_DIR, MPNN_OUTPUT_DIR, AF3_OUTPUT_DIR, AF3_JSON_DIR, FINAL_DIR, CYCLE1_DIR, CYCLE2_DIR, CYCLE3_DIR]:
        os.makedirs(d, exist_ok=True)

    # 2. Initialize Counter (Find highest existing number in output to avoid overwriting)
    existing_rf_designs = glob.glob(os.path.join(RF_OUTPUT_DIR, f"{RF_DESIGN_NAME}_*.pdb"))
    current_counter = 0
    if existing_rf_designs:
        try:
            # Tries to find the highest number in filenames like "Design_45.pdb"
            current_counter = max([int(f.split('_')[-1].split('.')[0]) for f in existing_rf_designs if '_' in f]) + 1
        except:
            pass
    logger.info("Counter starting at: %s", current_counter)

    already_processed_cifs = set()

    # 3. The Infinite Loop (Until we have 250 final designs)
    while len([f for f in os.listdir(FINAL_DIR) if f.endswith(".cif")]) < 250:
        
        final_designs_count = len([f for f in os.listdir(FINAL_DIR) if f.endswith(".cif")])
        logger.info("%s/250 Final Designs Collected", final_designs_count)
    
        logger.info("Step 1: Running De Novo RF...")
        
        # 1. Running de novo RFdiffusion
        files_for_MPNN, current_counter = run_rfdiffusion_denovo(
            logger=logger,
            runner_type=RUNNER_TYPE,
            target_gpu_uuid=TARGET_GPU_UUID,
            rf_image=RF_IMAGE,
            input_dir=INPUT_DIR,
            rf_output_dir=RF_OUTPUT_DIR,
            lab_rf_models=LAB_RF_MODELS,
            rf_input_name=RF_INPUT_NAME,
            rf_design_name=RF_DESIGN_NAME,
            rf_contigs=RF_CONTIGS,
            ppi_hot_spots=PPI_HOT_SPOTS,
            current_counter=current_counter,
            num_designs=RF_DENOVO_DESIGN_NUMBER,
        )

        
        if not files_for_MPNN: 
            logger.warning("RFdiffusion failed to generate files. Retrying...")
            continue

        # 2. Sequence & Validate
        files_for_json = run_mpnn_iterative(
                logger=logger,
                mpnn_env=MPNN_ENV,
                mpnn_home=MPNN_HOME,
                mpnn_output_dir=MPNN_OUTPUT_DIR,
                mpnn_temperature=MPNN_TEMPERATURE,
                mpnn_model_type=MPNN_MODEL_TYPE,
                mpnn_batch_size=MPNN_BATCH_SIZE,
                mpnn_num_batches=MPNN_NUM_BATCHES,
                mpnn_file_ending=MPNN_FILE_ENDING,
                mpnn_chain=MPNN_CHAIN,
                files_for_mpnn=files_for_MPNN
            )

        files_for_af3 = create_af3_json_iterative(
            files_for_json=files_for_json, 
            af3_json_dir=AF3_JSON_DIR, 
            logger=logger
        )

        files_for_filtering = run_af3_iterative(
                logger=logger,
                runner_type=RUNNER_TYPE,
                target_gpu_uuid=TARGET_GPU_UUID,
                af3_image=AF3_IMAGE,
                af3_output_dir=AF3_OUTPUT_DIR,
                lab_af3_models=LAB_AF3_MODELS,
                lab_af3_db=LAB_AF3_DB,
                files_for_af3=files_for_af3
            )
        
        # 3. Filter (Threshold: ipTM > 0.80, PAE < 5.0)
        de_novo_winners = filter_results_evolutionary(
            logger=logger,
            files_for_filtering=files_for_filtering, 
            target_dir=FINAL_DIR, 
            parent_score=None, 
            parent_pae=None
        )
        

        if not de_novo_winners:
            logger.warning("No promising designs found in this batch. Restarting De Novo RF Diffusion. ")
            continue 

        # =================================================================
        # Start partial diffusion  Cycle 1 -> 2 -> 3
        # =================================================================
        
        logger.info("Starting Loop for %s candidates...", len(de_novo_winners))

        for candidate in de_novo_winners:
            
            parent_iptm = candidate['iptm']
            parent_pae = candidate['pae']

            # Cycle 1 Designs with higher ipTM and lower PAE than de noco design are saved in CYCLE1_DIR. 
            ready_files = cif_to_pdb(candidates_list=[candidate], input_dir=INPUT_DIR, rf_target_contigs=RF_TARGET_CONTIGS, logger=logger) 
            
            files_for_MPNN, current_counter = run_rfdiffusion_iterative(
                logger=logger,
                runner_type=RUNNER_TYPE,
                target_gpu_uuid=TARGET_GPU_UUID,
                rf_image=RF_IMAGE,
                input_dir=INPUT_DIR,
                rf_output_dir=RF_OUTPUT_DIR,
                lab_rf_models=LAB_RF_MODELS,
                rf_target_contigs=RF_TARGET_CONTIGS,
                rf_design_name=RF_DESIGN_NAME,
                input_pdb_list=ready_files,    
                current_counter=current_counter,
                designs_per_input=PARTIAL_DESIGN_NUMBER,
                noise=PARTIAL_DIFFUSION_NOISE_1
            ) 
            

            files_for_json = run_mpnn_iterative(
                logger=logger,
                mpnn_env=MPNN_ENV,
                mpnn_home=MPNN_HOME,
                mpnn_output_dir=MPNN_OUTPUT_DIR,
                mpnn_temperature=MPNN_TEMPERATURE,
                mpnn_model_type=MPNN_MODEL_TYPE,
                mpnn_batch_size=MPNN_BATCH_SIZE,
                mpnn_num_batches=MPNN_NUM_BATCHES,
                mpnn_file_ending=MPNN_FILE_ENDING,
                mpnn_chain=MPNN_CHAIN,
                files_for_mpnn=files_for_MPNN,
            )

            files_for_af3 = create_af3_json_iterative(
                files_for_json=files_for_json, 
                af3_json_dir=AF3_JSON_DIR, 
                logger=logger
            )
            
            files_for_filtering = run_af3_iterative(
                logger=logger,
                runner_type=RUNNER_TYPE,
                target_gpu_uuid=TARGET_GPU_UUID,
                af3_image=AF3_IMAGE,
                af3_output_dir=AF3_OUTPUT_DIR,
                lab_af3_models=LAB_AF3_MODELS,
                lab_af3_db=LAB_AF3_DB,
                files_for_af3=files_for_af3
            )

            # Filter: Designs from Cycle 1 that have higher ipTM and lower PAE than their parent.
            c1_winners = filter_results_evolutionary(
                logger=logger,
                files_for_filtering=files_for_filtering, 
                target_dir=CYCLE1_DIR, 
                parent_score=parent_iptm, 
                parent_pae=parent_pae
            )
            

            if not c1_winners:
                logger.info("Candidate died at Cycle 1.")
                continue # Skip to the next candidate in the for loop

            logger.info("Cycle 1 produced %s branches. Diffuse all of them...", len(c1_winners))

            for c1_cand in c1_winners:
                logger.info("Processing C1 Branch: %s", os.path.basename(c1_cand['path']))

                # CYCLE 2 EXECUTION 
                ready_files_c1 = cif_to_pdb(
                    candidates_list=[c1_cand], 
                    input_dir=INPUT_DIR, 
                    rf_target_contigs=RF_TARGET_CONTIGS, 
                    logger=logger
                )
                
                # Noise 10
                files_for_MPNN, current_counter = run_rfdiffusion_iterative(
                    logger=logger,
                    runner_type=RUNNER_TYPE,
                    target_gpu_uuid=TARGET_GPU_UUID,
                    rf_image=RF_IMAGE,
                    input_dir=INPUT_DIR,
                    rf_output_dir=RF_OUTPUT_DIR,
                    lab_rf_models=LAB_RF_MODELS,
                    rf_target_contigs=RF_TARGET_CONTIGS,
                    rf_design_name=RF_DESIGN_NAME,
                    input_pdb_list=ready_files_c1,    
                    current_counter=current_counter,
                    designs_per_input=PARTIAL_DESIGN_NUMBER,
                    noise=PARTIAL_DIFFUSION_NOISE_2
                )

                files_for_json = run_mpnn_iterative(
                    logger=logger,
                    mpnn_env=MPNN_ENV,
                    mpnn_home=MPNN_HOME,
                    mpnn_output_dir=MPNN_OUTPUT_DIR,
                    mpnn_temperature=MPNN_TEMPERATURE,
                    mpnn_model_type=MPNN_MODEL_TYPE,
                    mpnn_batch_size=MPNN_BATCH_SIZE,
                    mpnn_num_batches=MPNN_NUM_BATCHES,
                    mpnn_file_ending=MPNN_FILE_ENDING,
                    mpnn_chain=MPNN_CHAIN,
                    files_for_mpnn=files_for_MPNN
                )
                
                files_for_af3 = create_af3_json_iterative(
                    files_for_json=files_for_json, 
                    af3_json_dir=AF3_JSON_DIR, 
                    logger=logger
                )

                files_for_filtering = run_af3_iterative(
                    logger=logger,
                    runner_type=RUNNER_TYPE,
                    target_gpu_uuid=TARGET_GPU_UUID,
                    af3_image=AF3_IMAGE,
                    af3_output_dir=AF3_OUTPUT_DIR,
                    lab_af3_models=LAB_AF3_MODELS,
                    lab_af3_db=LAB_AF3_DB,
                    files_for_af3=files_for_af3
                )

                # Filter Cycle 2 (Compare against C1 parent)
                c2_winners = filter_results_evolutionary(
                    logger=logger,
                    files_for_filtering=files_for_filtering, 
                    target_dir=CYCLE2_DIR, 
                    parent_score=c1_cand['iptm'], 
                    parent_pae=c1_cand['pae']
                )
                

                if not c2_winners:
                    continue # This specific branch died, move to next C1 candidate

    
                for c2_cand in c2_winners:
                        # CYCLE 3 EXECUTION 
                        ready_files_c2 = cif_to_pdb(
                            candidates_list=[c2_cand], 
                            input_dir=INPUT_DIR, 
                            rf_target_contigs=RF_TARGET_CONTIGS, 
                            logger=logger
                        )
                        
                        # Noise 5
                        files_for_MPNN, current_counter = run_rfdiffusion_iterative(
                            logger=logger,
                            runner_type=RUNNER_TYPE,
                            target_gpu_uuid=TARGET_GPU_UUID,
                            rf_image=RF_IMAGE,
                            input_dir=INPUT_DIR,
                            rf_output_dir=RF_OUTPUT_DIR,
                            lab_rf_models=LAB_RF_MODELS,
                            rf_target_contigs=RF_TARGET_CONTIGS,
                            rf_design_name=RF_DESIGN_NAME,
                            input_pdb_list=ready_files_c2,    
                            current_counter=current_counter,
                            designs_per_input=PARTIAL_DESIGN_NUMBER,
                            noise=PARTIAL_DIFFUSION_NOISE_3
                        ) 
                        
                        
                        
                        files_for_json = run_mpnn_iterative(
                            logger=logger,
                            mpnn_env=MPNN_ENV,
                            mpnn_home=MPNN_HOME,
                            mpnn_output_dir=MPNN_OUTPUT_DIR,
                            mpnn_temperature=MPNN_TEMPERATURE,
                            mpnn_model_type=MPNN_MODEL_TYPE,
                            mpnn_batch_size=MPNN_BATCH_SIZE,
                            mpnn_num_batches=MPNN_NUM_BATCHES,
                            mpnn_file_ending=MPNN_FILE_ENDING,
                            mpnn_chain=MPNN_CHAIN,
                            files_for_mpnn=files_for_MPNN
                        )

                        files_for_af3 = create_af3_json_iterative(
                            files_for_json=files_for_json, 
                            af3_json_dir=AF3_JSON_DIR, 
                            logger=logger
                        )

                        files_for_filtering = run_af3_iterative(
                            logger=logger,
                            runner_type=RUNNER_TYPE,
                            target_gpu_uuid=TARGET_GPU_UUID,
                            af3_image=AF3_IMAGE,
                            af3_output_dir=AF3_OUTPUT_DIR,
                            lab_af3_models=LAB_AF3_MODELS,
                            lab_af3_db=LAB_AF3_DB,
                            files_for_af3=files_for_af3
                        )

                        # Filter Cycle 3 (Compare against C2 parent) -> Save to CYCLE3_DIR
                        final_winners = filter_results_evolutionary(
                            logger=logger,
                             files_for_filtering=files_for_filtering, 
                            target_dir=CYCLE3_DIR, 
                            parent_score=c2_cand['iptm'], 
                            parent_pae=c2_cand['pae']
                        )

    logger.info("Pipeline complete.")
    