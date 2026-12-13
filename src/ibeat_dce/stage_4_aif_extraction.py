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

def get_aorta_mask_aif(volume, dir_output, subject_label, aorta_label=23):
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
    _save_aorta_mask(dir_output, subject_label, max_signal, aorta_mask)

    # save aif signal
    _save_aif_signal(volume, dir_output, subject_label, aif)

    return aorta_mask, aif

def _save_aorta_mask(dir_output, subject_label, max_signal, aorta_mask):
    dir_masks = os.path.join(dir_output, "masks")

    # save mask in the npy format 
    logging.info("saving mask in npy format...")
    np.save(os.path.join(dir_masks, f"{subject_label}_mask.npy"), aorta_mask)

    # visualise aorta mask using miblab mosaic_overlay function and save the mask
    logging.info("saving mask overlay in png format...")
    mosaic_overlay(
        max_signal,
        {'aorta': aorta_mask},
        os.path.join(dir_masks, f"{subject_label}_aorta_overlay.png"),
        margin=[16,16,2],
        opacity=0.6,
        verbose=0,
    )
    logging.info("finished saving the mask")
    return


def _save_aif_signal(volume, dir_output, subject_label, aif):
        dir_aifs = os.path.join(dir_output, "aifs")

        logging.info("saving AIF sugnal in csv format...")

        time = volume.coords[0]                                 
        df = pd.DataFrame({'time_s': time, 'aif_signal': aif})  
        df.to_csv(os.path.join(dir_aifs, f"{subject_label}_aif.csv"), index=False)

        logging.info("finished saving AIF")
        return


def run(build, logfile):
    logging.info("Stage 4 --- Extracting aorta masks and AIFs ---")
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)

    n_max = 1 # number of patients over which the code should be iterated

    for site in tqdm(SITES, desc="Going through sites..."):
        logging.info(f"processing site {site}...")

        dir_input = os.path.join(build, PIPELINE, "stage_3_data_harmonization", "Patients", site)
        
        # index one patient at a time: db.series on the whole site reads the header of every DICOM file
        patient_dirs = sorted(
            entry.path for entry in os.scandir(dir_input)
            if entry.is_dir() and entry.name.startswith("Patient__")
        )[:n_max] # trim to n_max patients (or all of them if n_max=None)

        for patient_dir in tqdm(patient_dirs, desc="Extracting aorta masks and AIFs"):
            for series in db.series(patient_dir, desc="DCE_kidneys_cor-oblique_fb"):
                subject_label = series[1] # subject label 

                # skip if the "aifs" forlder already has the if signal
                if os.path.exists(os.path.join(dir_output, "aifs", f"{subject_label}_aif.csv")):
                    logging.info(f"{subject_label} - skipped, already processed")
                    continue

                logging.info(f"processing series {subject_label}")
                volume = db.volume(series, 'TriggerTime') # get series volume

                get_aorta_mask_aif(volume, dir_output, subject_label, aorta_label=23)


if __name__ == '__main__':

    build = r"parh/to/data"
    pipe.run_stage(run, build, PIPELINE, __file__)
