import os
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dbdicom as db
import miblab_dl as dl
from miblab import pipe
from miblab_plot import mosaic_overlay
from tqdm import tqdm

PIPELINE = 'ibeat_dce'
SITES = {"Sheffield"}

def get_aorta_mask_aif(volume, subject_label, dir_masks, dir_aifs, aorta_label=23):
    signal = volume.values # signal extracted from volume
    affine = volume.affine # affine transforms extracted from volume

    max_signal = signal.max(axis=-1) # get max signal along the t axis (needed to get the scans where aorta is the brightest)
    
    logging.info(f"Attempting to autmatically label the aorta")
    label_image = dl.totseg(max_signal, affine=affine, task='total_mr') # get all labelled images
    aorta_mask = np.asarray(label_image) == aorta_label # get aorta mask
    if not aorta_mask.any():
        logging.error("Error: totseg did not find an aorta")
        return
    
    aif= signal[aorta_mask, :].mean(axis=0) # get aif extracted from the aorta

    # save aorta amask
    _save_aorta_mask(dir_masks, subject_label, max_signal, aorta_mask)

    # save aif signal
    _save_aif_signal(dir_aifs, volume, subject_label, aif)

    return aorta_mask, aif

def _save_aorta_mask(dir_masks, subject_label, max_signal, aorta_mask):
    # save mask in the npy format 
    logging.info("saving mask in npy format...")
    np.save(os.path.join(dir_masks, f"{subject_label}_mask.npy"), aorta_mask)

    # visualise aorta mask using miblab mosaic_overlay function and save the mask
    logging.info("saving mask overlay in png format...")
    mosaic_overlay(
        max_signal,
        {'aorta': aorta_mask},
        os.path.join(dir_masks, f"{subject_label}_aorta_overlay.png"),
 #       margin=[16,16,2],
        opacity=0.6,
        verbose=0,
    )
    logging.info("finished saving the mask")
    return


def _save_aif_signal(dir_aifs, volume, subject_label, aif):
        logging.info("saving AIF signal in csv format...")

        time = volume.coords[0]                                 
        df = pd.DataFrame({'time_s': time, 'aif_signal': aif})  
        df.to_csv(os.path.join(dir_aifs, f"{subject_label}_aif.csv"), index=False)

        logging.info("finished saving AIF")
        return


def run(build, logfile):
    logging.info("Stage 4 --- Extracting aorta masks and AIFs ---")
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)

    # define output paths and create the directories if they don't exist
    dir_masks = os.path.join(dir_output, "masks")
    dir_aifs = os.path.join(dir_output, "aifs")

    os.makedirs(dir_masks, exist_ok=True)
    os.makedirs(dir_aifs, exist_ok=True)

    n_max = 3# number of patients over which the code should be iterated

    for site in tqdm(SITES, desc="Going through sites..."):
        logging.info(f"processing site {site}...")

        dir_input = os.path.join(build, PIPELINE, "stage_3_data_harmonization", "Patients", site)
        # get number of files in total in the folder and set n_max to this number
        patient_dirs = sorted(
            entry.path for entry in os.scandir(dir_input)
            if entry.is_dir() and entry.name.startswith("Patient__")
        )
        n_patients = len(patient_dirs) if n_max is None else min(n_max, len(patient_dirs))
        patient_dirs = patient_dirs[:n_patients]
        # loop over n patients 
        for n in tqdm(range(n_patients), desc="looping over patient folders"):
            series = db.series(patient_dirs[n][0])
            subject_label = series[1]

            # skip if the "aifs" forlder already has the if signal
            if os.path.exists(os.path.join(dir_output, "aifs", f"{subject_label}_aif.csv")):
                logging.info(f"{subject_label} - skipped, already processed")
                continue

            logging.info(f"processing series {subject_label}")
            volume = db.volume(series, 'TriggerTime') # get series volume
            time = volume.coords[0]
            get_aorta_mask_aif(volume, subject_label, dir_masks, dir_aifs, aorta_label=23)


if __name__ == '__main__':

    build = r"X:\abdominal_imaging\Shared\Anna"
    pipe.run_stage(run, build, PIPELINE, __file__)
