from pathlib import Path
from lax_workflow import predict_checkpoint

CHECKPOINT = Path('/mnt/d/projects/CMR_4D/models/FSD_lax/model_weights/epoch_022.pt')
PREDICT_CASES = ['001']
OUTPUT_FOLDER = Path('/mnt/d/projects/CMR_4D/models/FSD_lax/predictions_epoch_022')
PREDICTION_GAUSSIAN_SIGMA = 2.0
BATCH_SIZE = 1

if __name__ == '__main__':
    predict_checkpoint(CHECKPOINT, PREDICT_CASES, OUTPUT_FOLDER, PREDICTION_GAUSSIAN_SIGMA, BATCH_SIZE)
