"""What the reader is told below each computed scene: a caption, then the steps of the story.

A step is (title, explanation) and lasts an equal share of the run, or (title, explanation, end) with
the share of the run at which it ends. A number after the steps is the length of the run in seconds, if
it isn't the usual 10.
"""

STORIES = {
    # section 1
    "neuron-border": ("One neuron with two features. The green arrow is its pair of weights", [
        ("Turn the weights", "The border always stands at a right angle to the arrow.", .4),
        ("Move the bias", "The border slides, but it doesn't turn.", .72),
        ("Make both larger", "The border stays. The sums grow: same answer, more confident.")], 12),
    "loss-landscape": ("Dark blue is low ground, the cross is the bottom. All three start at the same place", [
        ("Same slope", "The first step has the same direction everywhere.", .07),
        ("Different steps", "The learning rate η decides how far to go.", .5),
        ("Three endings", "Still on the way, arrived, or thrown out of the valley.")], 12),
    "neuron-by-hand": ("Four examples and every number of the training, rounded. The picture later jumps to steps 5, 10 and 100", [
        ("Guess", "Weights × inputs + bias. With zeros the guess is always 0.", .13),
        ("Measure", "Error = guess − truth. The mean of the squares is the loss.", .3),
        ("Find the slopes", "Each input shares the blame: multiply the error by it.", .47),
        ("Step, repeat", "Against the slopes. The loss falls from 7.25 toward 0.")], 24),
    "batch-noise": ("All three read the same number of rows. They differ in how many they read before each step, not in the learning rate", [
        ("One pass", "All 256 rows: one step so far. One row at a time: 256 steps.", .1),
        ("The race", "Many rough steps arrive long before a few exact ones.", .5),
        ("The end", "One row at a time keeps jumping around. 16 rows is a good middle.")]),
    "xor-fold": ("Two hidden neurons learn to bend the plane. Both pictures show the same points at the same moment", [
        ("No line works", "Equal colors sit in opposite corners.", .15),
        ("Bend the plane", "Training moves the gray grid, and the points move with it.", .7),
        ("Now a line works", "The white line is straight on the right. On the left it is bent.")], 12),
    "relu-pieces": ("Each neuron adds one bend (orange dot), placed where it helps most. The weights are then fitted again", [
        ("No hidden neuron", "Only a straight line is possible.", .08),
        ("Add bends", "Every new neuron lets the line turn once more.", .6),
        ("Close enough", "With 12 bends the pieces follow the wave.")], 12),
    "depth-folds": ("Every layer folds its input in half, like a sheet of paper, with only two neurons", [
        ("One fold", "Two neurons make one bend: up, then down.", .16),
        ("Fold the folded", "The next layer folds everything at once, so the pieces double.", .7),
        ("64 against 13", "The same 12 neurons in one layer can only add bends.")], 12),
    "cross-entropy": ("The network gets more and more wrong: the share of the true class falls from 99% to almost 0", [
        ("Nearly right", "Both losses are small, and so is the push.", .3),
        ("Wrong", "Cross-entropy grows without a limit. Squared error stops at 1.", .7),
        ("Totally wrong", "Squared error has no push left just when it's needed most.")]),
    "cross-entropy-by-hand": ("The true answer is \"dog\". The slopes of the scores, once by formula and once by trying", [
        ("Shares", "e to the power of each score, divided by the sum.", .22),
        ("Slope by formula", "Share minus truth. That is all.", .4),
        ("Slope by trying", "Add 0.01 to a score and see how much the loss changes.", .655),
        ("Other scores", "Right: tiny slopes. Wrong and sure: slopes near 1.")], 24),
    "backprop-by-hand": ("One example goes through a network with nine parameters. x = (1, 2), the right answer is 3", [
        ("Error at the end", "The answer is 2, one too low: δ = −1.", .12),
        ("Last layer", "Slope = δ × what came in from below.", .23),
        ("Pass it back", "δ₁ = δ·v₁ and δ₂ = δ·v₂. Then the same rule again.", .5),
        ("Update all", "One small step for all nine. The answer becomes 2.65.")], 24),
    "gradient-check": ("Slope by nudging against slope by backpropagation, for one weight of a small network", [
        ("Big nudge", "The blue line through both dots has the wrong tilt.", .3),
        ("Smaller nudges", "It turns into the true slope (dashed). Both ways is far better.", .5),
        ("Too small", "Now rounding errors of the computer take over.")]),
    "border-training": ("120 noisy points, a network with two hidden layers of 48 neurons", [
        ("A simple guess", "At first the border is nearly straight.", .35),
        ("It bends", "Both losses fall while the spiral appears.", .62),
        ("It memorizes", "Training loss goes to 0, but validation loss turns and climbs.")], 12),
    "digits-training": ("1,300 real handwritten digits to learn from, 497 others to check. Each step looks at 32 of them", [
        ("Pure guessing", "Ten classes, so about 10% are right.", .15),
        ("The easy ones", "After 100 steps 9 of 10 digits are right. This one is still unclear.", .62),
        ("The hard one", "The share moves to the right class at last.")], 12),
    # sections 2 to 4
    "activation-slopes": ("Four activation functions and their slopes. Learning passes through the slope", [
        ("In the middle", "Just above 0 all have a slope, but the sigmoid never more than 0.25.", .09),
        ("Far to the right", "Sigmoid and tanh go flat: slope almost 0. ReLU and GELU keep 1.", .47),
        ("Far to the left", "Now ReLU and GELU are flat too. ReLU is exactly 0.")], 12),
    "dead-relu": ("128 hidden ReLU neurons learn to read digits, with a good and with a too large learning rate", [
        ("All busy", "Nearly every neuron answers to some digits.", .07),
        ("Knocked out", "Large steps push neurons to where no digit reaches them.", .6),
        ("For good", "A silent neuron has slope 0, so it hardly ever comes back.")]),
    "vanishing-gradients": ("20 layers, at the start of training. The scale on the left is logarithmic", [
        ("Walk back", "Start at the last layer and follow the slopes toward the input.", .2),
        ("The gap grows", "Each sigmoid layer divides them by about 4. ReLU keeps the size.", .5),
        ("The price", "Without slopes the first layers can't learn. Orange stays at guessing.")]),
    "product-by-hand": ("What is left of a slope of 1 after many layers", [
        ("One layer", "A factor of 0.25 looks harmless.", .13),
        ("Ten layers", "0.25 leaves a millionth. 1.5 makes it 58 times larger.", .65),
        ("Fifty layers", "Only a factor near 1 survives. All tricks of this section aim at it.")], 16),
    "gradient-clipping": ("The same start on a plain with a cliff. Only the length of the step differs", [
        ("A calm walk", "The ground is almost flat, both paths agree.", .13),
        ("The cliff", "The slope is huge here. Left, the step is thrown far away.", .3),
        ("Two endings", "Left has to walk all the way back. Right simply steps down.")]),
    "symmetry": ("Six hidden neurons try to learn XOR. Each dot is one neuron", [
        ("Two starts", "Left all six have the same weights, right they are random.", .08),
        ("Same in, same out", "Equal neurons get equal slopes, so they stay equal forever.", .6),
        ("One against six", "Left works like a single neuron. Right each finds its own job.")]),
    "init-spread": ("1,000 random inputs pass through 10 ReLU layers of 256 neurons. No training yet", [
        ("Layer 1", "The three starts look nearly the same.", .1),
        ("Layer by layer", "Orange shrinks to a needle at 0. Green gets flatter and flatter.", .7),
        ("Only He holds", "Blue keeps its width. The others are off by a factor of about 30.")]),
    "init-by-hand": ("Why the variance of the weights should be 2/n: a prediction, checked with random networks", [
        ("One sum", "n products, each with variance of w × mean of x².", .2),
        ("ReLU halves", "It turns negative values into 0, half of all squares.", .3),
        ("Factor ½", "With 1/n the signal halves in every layer.", .54),
        ("Factor 1", "4/n doubles it. 2/n keeps it: He initialization.")], 24),
    "batch-norm": ("The same network with 3 hidden layers, trained with three learning rates", [
        ("Small steps", "Both learn. Batch norm is faster.", .3),
        ("Larger steps", "Blue gets faster still. Orange is slower to settle.", .65),
        ("Too large", "Without batch norm the network breaks and falls back to guessing.")]),
    "batch-norm-by-hand": ("What batch norm does to one neuron and a batch of four examples", [
        ("Mean, spread", "The mean is 5. The typical distance from it is 2.24.", .23),
        ("Center", "Subtract the mean: now they balance around 0.", .45),
        ("Same scale", "Divide by the spread: now it is exactly 1.", .66),
        ("Scale, shift", "γ and β put them where the next layer wants them.")], 20),
    "batch-norm-modes": ("A trained network judges new digits with the mean and spread of the current batch, or with the running average", [
        ("One at a time", "A single example minus itself is 0. All information is gone.", .1),
        ("Small batches", "The mean jumps around from batch to batch.", .6),
        ("Use the average", "The running average doesn't depend on who else is in the batch.")]),
    "residual-depth": ("Every network has 32 neurons per layer and gets the same 400 steps. Mean of 3 runs", [
        ("4 layers", "No difference yet.", .175),
        ("Deeper", "Plain networks learn more slowly with every added layer.", .75),
        ("40 layers", "Shortcuts make depth harmless.")], 14),
    "momentum": ("A long, narrow valley, 50 times steeper across than along. The bottom is in the middle", [
        ("Zigzag", "The slope points at the opposite wall, not at the goal.", .2),
        ("Averaging", "Left-right cancels out. The steps along the valley add up.", .6),
        ("30 steps later", "Without momentum there is still a long way to go.")]),
    "optimizer-race": ("A bent valley. Each optimizer uses the best of three learning rates: 0.03, 0.1 or 0.3", [
        ("Down the wall", "The first steps are easy: the slope is steep.", .12),
        ("Along the valley", "Here the slope is tiny, and so are the steps of plain SGD.", .55),
        ("Who arrives?", "The winner changes with the surface. This one is only an example.")], 12),
    "adam-by-hand": ("Five steps of Adam for one weight that starts at 1", [
        ("Two averages", "m follows the slope, v its square. Both start at 0.", .3),
        ("Too small", "After one step m is only 0.2, though the slope is 2.", .36),
        ("Correct, divide", "m̂ / √v̂ is about 1, so each step is about 0.1.", .52),
        ("Repeat", "The steps stay near 0.1 while the slope shrinks.")], 24),
    "adamw": ("300 weights of each kind get slopes that are pure noise. Only the penalty should move them", [
        ("Same start", "All weights are 1 and should shrink.", .1),
        ("Left: unfair", "Adam divides the penalty by the size of the slopes, too.", .6),
        ("Right: even", "AdamW shrinks all weights by the same share, whatever their slopes.")]),
    "learning-rate-finder": ("One short run in which the learning rate grows a little with each step", [
        ("Flat, then falling", "Too small to matter, then the useful range.", .45),
        ("Exploding", "Too large. Choose a value about 3 to 10 times below this point.", .68),
        ("Check", "Blue was chosen well. Green is too slow, orange breaks.")]),
    "schedules": ("The same small network with three plans for the learning rate. One training label in five is wrong", [
        ("Start", "Warmup begins with tiny steps, while the weights are still random.", .12),
        ("Middle", "Large steps make progress, but they also shake.", .5),
        ("Landing", "Small steps at the end stop the shaking. A constant rate keeps following every wrong label.")]),
    "batch-size-scaling": ("Larger batches mean fewer steps per pass over the data. Mean of 5 runs", [
        ("Same rate", "Batch 256 makes 16 times fewer steps than batch 16, so it lags behind.", .5),
        ("Rate × 4", "Batch 64 with 4 times the rate keeps up with batch 16.", .75),
        ("Rate × 16", "The rule has a limit: 1.6 is too large for this network.")], 12),
    "weight-decay": ("60 noisy points and a network that is far too large for them", [
        ("No penalty", "The border bends around single points.", .12),
        ("More penalty", "The border calms down, and the validation loss falls.", .61),
        ("Too much", "Now even the real pattern is too expensive.")], 12),
    "dropout": ("400 digits, one in five with a wrong label. The small network is a sketch, the curves are real", [
        ("Switch off half", "At each step chance decides who may work.", .2),
        ("Nobody can rely", "Without dropout, neurons team up to memorize the wrong labels.", .75),
        ("Everybody works", "After training all neurons are used.")], 12),
    "dropout-by-hand": ("Three neurons, each switched off with probability p = 0.5: eight equally likely draws", [
        ("Draw", "Filled is on, empty is off. Add what is left.", .3),
        ("Too small", "On average only half of the full sum arrives: 6 of 12.", .75),
        ("Scale up", "Divided by 1 − p the mean is 12: the same as with all of them.")], 18),
    "augmentation": ("1,300 training digits, or the same digits shifted by one pixel in every direction", [
        ("Free examples", "A shifted digit is still the same digit.", .25),
        ("Slower start", "Nine times as many different examples are harder to memorize.", .6),
        ("It pays off", "On shifted digits the first network fails. It never saw any.")]),
    "double-descent": ("150 training digits, some with wrong labels. Only the number of hidden neurons changes. Mean of 12 runs", [
        ("The usual story", "More neurons help, until the network starts to memorize.", .35),
        ("The peak", "It can just barely fit all labels, with huge weights.", .565),
        ("Second descent", "With room to spare there are calmer solutions, and errors fall again.")]),
    # sections 5 and 6
    "convolution-by-hand": ("A kernel that looks for \"dark on the left, bright on the right\"", [
        ("Lay it on", "The window covers 3 × 3 pixels of the image.", .11),
        ("Multiply, add", "Nine products, one sum: how well does this place fit the kernel?", .325),
        ("Slide on", "One step to the right, the same nine weights again. Large numbers mark the edge.")], 20),
    "edge-kernels": ("The same digit, seen through three different kernels. Bright means: a strong match", [
        ("Slide", "All three kernels visit every pixel, row by row.", .3),
        ("Left and right", "The second picture lights up at left edges, the third at upper edges.", .75),
        ("Learned", "Here people chose the weights. A network finds its own.")]),
    "pooling-shift": ("A digit moves to the right, one pixel at a time", [
        ("Start", "Left the pixels, in the middle the largest value of each block.", .19),
        ("One pixel", "The blocks change about half as much as the pixels. That helps, but it is no magic.", .39),
        ("Anywhere", "Only the maximum of the whole picture never changes. Many networks end with such a step.")]),
    "parameter-sharing": ("Left: arithmetic. Right: two real networks, trained on centered digits only. Mean of 3 runs", [
        ("Larger images", "Dense weights grow with every pixel. Kernels stay the same.", .46),
        ("Fewer weights", "Convolutions do better on moved digits, with a fifth of the parameters.", .85),
        ("Not magic", "49% isn't good. Deeper networks and shifted examples do the rest.")]),
    "feature-maps": ("A small convolutional network learns to read digits. Nobody tells it which kernels to use", [
        ("Random kernels", "The maps show the digit, but nothing useful.", .1),
        ("Kernels change", "Training turns them into detectors for edges and strokes.", .6),
        ("Settled", "Each map answers another question about the picture.")]),
    "transfer-learning": ("Pretrained on digits 0 to 6. Then 7, 8 and 9 must be learned from a few examples. Mean of 12 runs", [
        ("1 per class", "The pretrained features help right away.", .155),
        ("5 to 20", "Frozen layers win: few new weights, little to memorize.", .82),
        ("50 per class", "Now fine-tuning and even training from scratch catch up.")], 14),
    "forgetting": ("A network knows the digits 0 to 4. Now it only sees 5 to 9", [
        ("Before", "It is nearly perfect on the old ones.", .1),
        ("Overwritten", "The new digits push the weights away. Nothing protects the old ones.", .65),
        ("Slower steps", "A small learning rate delays forgetting, but doesn't prevent it.")]),
    "embedding-training": ("11 words of a made-up language learn to predict their neighbors", [
        ("Random places", "At first the position of a word says nothing.", .12),
        ("Same neighbors", "\"cat\" and \"dog\" appear in the same places, so they get pushed the same way.", .6),
        ("Groups", "Animals, foods and verbs found each other. Nobody told the network.")]),
    "rnn-by-hand": ("A network with a memory of one number reads four inputs", [
        ("Read", "Mix the new input with the old memory, then squeeze it with tanh.", .13),
        ("Fade", "Without new input the memory shrinks by itself.", .41),
        ("Echo", "After three more inputs, 29% of a change at step 1 is left.")], 18),
    "rnn-memory": ("Two untrained networks read 40 random words. How much of the first one is left?", [
        ("Early", "Both still know the first word.", .1),
        ("Later", "The plain RNN overwrites it. The LSTM starts with open forget gates.", .6),
        ("The way back", "The slope for learning shrinks in the same way.")]),
    "recall-task": ("The first symbol of a sequence must be named at the end. Dashed: guessing. Mean of 3 runs", [
        ("5 symbols", "Easy for both.", .24),
        ("Longer", "The plain RNN needs more and more steps to learn it.", .745),
        ("30 symbols", "The LSTM learns it quickly. The plain RNN doesn't learn it reliably any more.")], 14),
    "attention-by-hand": ("One word asks three others. Two questions, one after the other", [
        ("Compare", "The query times each key: how well do they match?", .2),
        ("Shares", "Softmax turns the scores into shares that add up to 1.", .36),
        ("Collect", "Each value counts with its share. The sum is the answer.", .74),
        ("New question", "Same keys, same values. Another query reads something else.")], 24),
    "attention-map": ("A small model learns to write a sequence backwards. Bright: this position is looked at", [
        ("Everywhere", "Untrained, each output looks a little at all inputs.", .1),
        ("A pattern", "The right places get brighter, because that lowers the loss.", .6),
        ("The diagonal", "Output 1 reads input 8, output 2 reads input 7. It found the rule.")]),
    # sections 7 and 8
    "autoencoder": ("Every digit has to pass through two numbers. Left: these two numbers, right: what comes out", [
        ("A blur", "At first everything comes out the same.", .2),
        ("The map unfolds", "Similar digits land close together, though no label is used.", .7),
        ("Recognizable", "Two numbers instead of 64. Some details are lost.")], 12),
    "vae-latent": ("Rings: six random points, drawn from a bell around 0. Right: what each decoder makes of them", [
        ("Two maps", "The left one spreads as far as it likes. The right one is a compact cloud around 0.", .19),
        ("Draw points", "On the left they all land in the same crowded spot of the map.", .75),
        ("New digits", "On the right they land all over the map, so different digits come out.")], 14),
    "vae-by-hand": ("The loss of a variational autoencoder for one example, with four possible bells", [
        ("Draw", "z is the center plus the spread times a random number.", .16),
        ("Rebuild", "Decode z and measure the miss.", .31),
        ("Stay close", "KL grows when the bell is far away or very narrow.", .5),
        ("Compromise", "The best row is neither the exact one nor the target bell.")], 24),
    "gan-training": ("Background: blue where the detective says \"real\", orange where it says \"fake\"", [
        ("Easy to tell", "The first fakes are a random blob.", .2),
        ("The chase", "Fakes move to where the background is blue. The detective adapts.", .7),
        ("Can't tell", "The fakes cover the shape and the detective is at 50%.")], 14),
    "mode-collapse": ("Real points (blue) form eight groups. The right forger has a 5 times larger learning rate and more momentum", [
        ("Start", "All fakes are in one heap.", .1),
        ("Left spreads", "It finds one group after the other.", .6),
        ("Right collapses", "It hurries from one place to the next and never covers all groups.")], 12),
    "diffusion-forward": ("Noise is added in 40 small steps. Nothing is learned here", [
        ("A clear shape", "At step 0 it is the picture alone.", .1),
        ("Fading", "The picture shrinks a little and noise is added, again and again.", .7),
        ("Pure noise", "At the end nothing of the heart is left.")]),
    "diffusion-by-hand": ("A \"picture\" of only two numbers, (2, 1), and one draw of noise, (0.5, −1)", [
        ("Start", "ᾱ = 1: only picture.", .1),
        ("Mix", "One formula gives any noise level directly, without the steps between.", .68),
        ("The way back", "Who knows the noise can compute the picture. So the network learns the noise.")], 20),
    "diffusion-reverse": ("A trained network with two hidden layers walks 260 random points back in 40 steps", [
        ("Pure noise", "The orange lines show where the network wants some of them to go.", .15),
        ("Small steps", "Remove a bit of the guessed noise, add a little fresh noise.", .75),
        ("New points", "They lie on the heart, but all of them are newly made.")], 12),
    "contrastive": ("Each digit is shifted and gets some noise, twice. The network should notice that both are the same", [
        ("Scattered", "Partners (joined by a line) are not yet closer than others.", .1),
        ("Pull and push", "Partners attract each other, all others push away.", .7),
        ("Order", "Partners meet, and the circle is used evenly. No labels were needed.")]),
    "contrastive-by-hand": ("Three photos and three texts. Each photo should find its own text: the idea behind CLIP", [
        ("Compare", "The diagonal holds the right pairs.", .24),
        ("Row by row", "Softmax: which text fits this photo best?", .37),
        ("Loss", "Only the share of the right text counts.", .69),
        ("Temperature", "Smaller τ sharpens the shares: 1, then 0.5, then 0.1.")], 24),
    "mixed-precision": ("All slopes of a trained network, multiplied by a loss scale and stored in 16 bits", [
        ("Lost", "FP16 can't store numbers this small. They become 0.", .17),
        ("Scale the loss", "A factor on the loss moves all slopes to the right.", .85),
        ("Nothing lost", "Divide by the factor before the step. bfloat16 never needed it.")]),
    "memory-by-hand": ("Where the memory goes in training, and what each trick saves", [
        ("Four parts", "Weights, slopes, Adam and activations: 40 GB.", .39),
        ("bf16", "Half the bytes for activations.", .55),
        ("Smaller batch", "Accumulate the slopes of four small batches.", .72),
        ("Checkpoints", "Keep few activations, compute the others again.")], 20),
    "distillation": ("A teacher with 256 hidden neurons, students with 16. Both kinds see the same 100 images. Mean of 8 runs", [
        ("A bare label", "It says only which class is right.", .2),
        ("Softer shares", "The teacher also says what it looks similar to.", .37),
        ("Better student", "More information per image, so it learns more from the same 100.")]),
    "curve-gallery": ("Six real training runs, each with one mistake. Read the symptom first, then guess the cause", [
        ("Learning rate", "Runs 1 and 2: the training loss itself doesn't go down as it should.", .327),
        ("The gap", "Runs 3 and 4: training is fine, validation isn't.", .66),
        ("The data", "Runs 5 and 6: nothing is wrong with the network.")], 24),
    "one-batch": ("The same network twice. The bug: softmax in the model and again inside the loss", [
        ("One batch only", "A healthy network can learn 16 images by heart.", .3),
        ("Stuck at 1.46", "The buggy one can't get lower. Now you know something is wrong.", .7),
        ("Without the test", "Accuracy looks almost normal, so the bug would stay unnoticed.")]),
    # side by side (compare.py)
    "compare-activations": ("The same network with four activations, trained on digits, and then made deeper and deeper. Mean of 3 runs", [
        ("2 layers", "All four learn. Sigmoid is the slowest.", .14),
        ("Deeper", "Sigmoid stops learning: its slopes vanish on the way back.", .6),
        ("12 layers", "The other three still work.")], 14),
    "compare-optimizers": ("One network, four optimizers, ten learning rates each. Losses above 3.2 are drawn at 3.2. Mean of 3 runs", [
        ("At their best", "Well tuned, all four learn. SGD needs the longest.", .5),
        ("Now detune them", "Too small on the left, too large on the right.", .75),
        ("Not the same scale", "The good range of Adam lies far left of the one of SGD.")], 14),
    "compare-sequences": ("Read 12 symbols, then answer: which one stood at place k? Dashed: guessing. Mean of 3 runs", [
        ("Nobody knows", "Untrained, all three guess: 25%.", .035),
        ("Attention looks it up", "Every place is equally far away for it.", .5),
        ("The others remember", "They must squeeze all symbols into one memory, and much gets lost.")], 14),
    "compare-generators": ("Each model learns to make points like the gray ones. The curves are the mean of 4 runs, the maps show one run", [
        ("A blob", "Untrained, all three only make noise.", .1),
        ("Finding the groups", "The VAE leaves a mist between them. The GAN is sharp first.", .6),
        ("Three characters", "This GAN misses the 8th group. Diffusion is slow but complete.")], 14),
}
