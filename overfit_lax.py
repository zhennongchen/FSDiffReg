from pathlib import Path
from lax_workflow import train, predict

CASE_IDS = ['001', '002', '003', '004', '005', '006', '007', '008', '009', '010',]
PRETRAINED_CHECKPOINT = Path('/mnt/d/projects/CMR_4D/models/FSD_lax/model_weights/epoch_122.pt')
MAX_EPOCHS = 100
PATIENCE = 5
SAVE_EVERY = 10000
BATCH_SIZE = 5
PREDICTION_BATCH_SIZE = 1
LEARNING_RATE = 1e-4
PREDICTION_GAUSSIAN_SIGMA = 2.0
SIMILARITY_WEIGHT = 5.0
SMOOTHNESS_WEIGHT = 20.0
DIFFUSION_WEIGHT = 1.0
DICE_WEIGHT = 10.0

if __name__ == '__main__':
    weights = {'similarity': SIMILARITY_WEIGHT, 'smoothness': SMOOTHNESS_WEIGHT,
               'diffusion': DIFFUSION_WEIGHT, 'dice': DICE_WEIGHT}
    for case in CASE_IDS:
        model, out, data = train([case], [], MAX_EPOCHS, SAVE_EVERY, LEARNING_RATE,
                                 BATCH_SIZE, weights, overfit=True, patience=PATIENCE,
                                 pretrained_checkpoint=PRETRAINED_CHECKPOINT)
        predict(model, data, out / 'predictions', PREDICTION_GAUSSIAN_SIGMA,
                PREDICTION_BATCH_SIZE, case_subfolder=False)
