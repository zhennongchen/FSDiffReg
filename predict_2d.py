from pathlib import Path
from workflow import run_predict

CHECKPOINT=Path('/mnt/d/projects/CMR_4D/models/FSD_2d/model_weights/epoch_300.pt')
PREDICT_CASES=['106']
PREDICTION_GAUSSIAN_SIGMA=2.0
BATCH_SIZE=1

if __name__=='__main__':run_predict(2,CHECKPOINT,PREDICT_CASES,PREDICTION_GAUSSIAN_SIGMA,BATCH_SIZE)
