from pathlib import Path
from workflow import run_predict, case_ids_for_group

CHECKPOINT=Path('/mnt/d/projects/CMR_4D/models/FSD_3d/model_weights/epoch_022.pt')
PREDICTION_FOLDER='predictions_epoch_022'
PREDICTION_GAUSSIAN_SIGMA=2.0
BATCH_SIZE=1

if __name__=='__main__':
    PREDICT_CASES=case_ids_for_group('TR')[:5]+case_ids_for_group('VAL')[:5]
    run_predict(3,CHECKPOINT,PREDICT_CASES,PREDICTION_GAUSSIAN_SIGMA,BATCH_SIZE,PREDICTION_FOLDER)
