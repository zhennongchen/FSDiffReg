from workflow import case_ids_for_group
from lax_workflow import train

TRAIN_CASES = case_ids_for_group('TR')
VAL_CASES = case_ids_for_group('VAL')
MAX_EPOCHS = 200
VALIDATE_EVERY = 2
BATCH_SIZE = 10
LEARNING_RATE = 1e-4
SIMILARITY_WEIGHT = 5.0
SMOOTHNESS_WEIGHT = 20.0
DIFFUSION_WEIGHT = 1.0
DICE_WEIGHT = 10.0

if __name__ == '__main__':
    weights = {'similarity': SIMILARITY_WEIGHT, 'smoothness': SMOOTHNESS_WEIGHT,
               'diffusion': DIFFUSION_WEIGHT, 'dice': DICE_WEIGHT}
    train(TRAIN_CASES, VAL_CASES, MAX_EPOCHS, VALIDATE_EVERY, LEARNING_RATE, BATCH_SIZE, weights)
