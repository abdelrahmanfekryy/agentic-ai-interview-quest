"""What the reader is told below each computed scene: a caption, then the steps of the story.

A step is (title, explanation) and lasts an equal share of the run, or (title, explanation, end) with
the share of the run at which it ends. A number after the steps is the length of the run in seconds, if
it isn't the usual 10. A second number is the height of a tall picture: it shows its steps itself, so it may have
more than four.
"""

STORIES = {
    "loss-minimization": ("Learning means finding the bottom of the loss curve. The line and the dot are the same model", [
        ("Try a slope", "The orange lines are the mistakes of this slope."),
        ("Read its loss", "Every slope has one loss. A bad slope sits high on the curve."),
        ("Stop at the bottom", "The lowest point of the curve is the best line.")]),
    "gradient-descent": ("The same curve with three learning rates. Orange is the slope under your feet", [
        ("Feel the slope", "It tells you which way is down, and how steep it is.", .1),
        ("Step downhill", "The step is slope × learning rate, so steps shrink near the bottom.", .5),
        ("Too long a step", "On the right every step lands higher on the other side.")]),
    "sgd": ("All three made 80 updates, but the first one read 200 rows for each of them and the last one read 1", [
        ("Same start", "Each path wants to reach the cross in the middle.", .12),
        ("Fewer rows, rougher path", "A few random rows give a rough direction that is right on average.", .5),
        ("Noise at the end", "One row at a time never settles. It circles the best point.")]),
    "feature-scaling": ("Left: one feature is 5 times larger than the other. Right: both have the same scale", [
        ("Raw: a canyon", "The steep side sends each step to the opposite wall.", .3),
        ("Scaled: a bowl", "Downhill points straight at the middle, so few steps are enough.", .6),
        ("Same work, other result", "After 24 steps the raw version still isn't there.")]),
    "overfitting": ("Training error always likes more flexibility. Error on new data does not", [
        ("Too simple", "A straight line misses the wave. Both errors are high.", .15),
        ("Just right", "Degree 5 follows the wave and ignores the noise.", .38),
        ("Memorizing", "The curve now chases single points, and the validation error explodes.")]),
    "regularization": ("The same flexible curve all the time. Only the price of large weights goes up", [
        ("Free of charge", "The model bends wildly to reach single points.", .2),
        ("Raise the price", "It bends only where many points ask for it.", .5),
        ("Too expensive", "Now even the real wave costs too much, and the line goes flat.")]),
    "bias-variance": ("60 fresh samples of the same data, one fit for each. White is the truth", [
        ("One sample, one fit", "Each thin blue line was fitted to another random sample.", .2),
        ("Watch the bundle", "Tight means low variance. Wide means every sample tells another story.", .65),
        ("Compare the average", "Orange far from white means high bias.")]),
    "cross-validation": ("One fold alone would have reported anything from 0.65 to 0.90", [
        ("Hide one fold", "Train on four parts, score on the hidden one.", .17),
        ("Take turns", "Every part is hidden once, so every row is used for both.", .82),
        ("Average", "Report the mean and the spread, not one lucky number.")]),
    "data-leakage": ("There is nothing to learn here: labels and features are random", [
        ("Few features", "Both ways report about 50%, which is the truth.", .15),
        ("More to pick from", "Picking the best 10 on all rows finds lucky ones, and the score climbs.", .7),
        ("93% on pure noise", "Picking again inside every fold stays honest at 50%.")]),
    "linear-regression": ("Each square is one squared error. The best line has the smallest total area", [
        ("Start anywhere", "A bad line builds huge squares.", .12),
        ("Shrink the squares", "Each step turns the line so that the total area gets smaller.", .6),
        ("Nothing left to gain", "Any other line would have a larger total area.")]),
    "linear-regression-by-hand": ("Four points and every number of the fit, rounded. After step 5 the picture jumps to steps 10, 100 and 1,000", [
        ("Predict", "Put every x into the line. At β₀ = 0, β₁ = 0 it says 0 for all.", .18),
        ("Measure", "Errors, then squares. Their sum is the SSE: 138.", .38),
        ("Find downhill", "Two sums give two slopes, one for β₁ and one for β₀.", .56),
        ("Move, repeat", "Step against the slopes. The SSE falls to 0.80 and stays.")], 24),
    "correlation": ("50 points on a common scale. The line in the last picture would be flat, but the relation is strong", [
        ("Let points vote", "Upper right and lower left vote for plus, the other corners for minus.", .23),
        ("Slide r", "From +0.9 to −0.9. R² is r squared, so the sign gets lost.", .69),
        ("Zero isn't nothing", "A clear curve can have r = 0. Always look at the plot.")], 14),
    "residual-plots": ("Four data sets with nearly the same line. Turned flat, three of them show a problem", [
        ("Healthy", "Turn the line flat. A band without a shape is left."),
        ("Curve", "A bow: the line misses a bend in the data."),
        ("Funnel", "The errors grow with x. One ± can't fit all."),
        ("Memory", "Neighbors share their errors. Rows repeat each other.")], 16),
    "slope-uncertainty": ("500 simulated samples of 12 deliveries each. The true slope is 3 minutes per km", [
        ("Collect again", "Each new sample of 12 deliveries gives a slightly different line.", .42),
        ("Pile up the slopes", "They form a bell around the true slope.", .82),
        ("Compare with 0", "Blue is within 2 standard errors. Zero is far outside.")], 16),
    "two-intervals": ("Blue: where the true line could be. Orange: where one new delivery could be. Both at 95%", [
        ("Few rows", "With 12 deliveries both bands are wide, most of all beyond the data.", .23),
        ("Collect more", "The blue band shrinks: we get to know the line.", .75),
        ("What remains", "The orange band stays. Single deliveries differ, whatever we know.")], 14),
    "multicollinearity": ("The true weights are 1 and 1 (the cross). Every orange dot is a refit on fresh noise", [
        ("Separate features", "Both weights are found well.", .12),
        ("They become twins", "The dots stretch along a line: only the sum of the weights is certain.", .8),
        ("Unstable weights", "One goes up, the other down. The predictions hardly change.")], 14),
    "least-squares-derivation": ("Line 8 as a picture, with one feature and the same four points. Flat orange means: slope zero", [
        ("Flatten β₀", "Hold β₁ still. Flat is where β₀ = mean of y − β₁ · mean of x.", .42),
        ("Flatten β₁", "Use that β₀ everywhere. Now only β₁ is left: one curve, one bottom.", .84),
        ("Both are flat", "β₁ = 9/5 = 1.80 and β₀ = 1.00. No small change can help any more.")], 14),
    # the closed-form solution (closed_form.py)
    "closed-form": ("Every new line is built from parts of the line above it. Small gray: the sizes of the tables, rows × columns", [
        ("The model", "", 0.1104),
        ("The errors", "", 0.2104),
        ("Add up the squares", "", 0.3104),
        ("All rows at once", "", 0.4104),
        ("As a product", "", 0.5104),
        ("Multiply out", "", 0.6104),
        ("Join the twins", "", 0.7104),
        ("Slopes, set to zero", "", 0.8104),
        ("Normal equations", "", 0.9104),
        ("Solve", ""),
    ], 60, 726),
    "closed-form-pseudoinverse": ("Lines 11 to 18 lead from the inverse to the pseudoinverse. Lines 19 to 22 prove its four rules", [
        ("Give it a name", "", 0.0920),
        ("Split X", "", 0.1753),
        ("XᵀX", "", 0.2587),
        ("Its inverse", "", 0.3420),
        ("Put together", "", 0.4253),
        ("Σ⁺", "", 0.5087),
        ("X⁺ for every X", "", 0.5920),
        ("The best weights", "", 0.6753),
        ("Two products", "", 0.7587),
        ("Rules 3 and 4", "", 0.8420),
        ("Rule 1", "", 0.9253),
        ("Rule 2", ""),
    ], 72, 860),
    "pseudoinverse-by-hand": ("All numbers for the points (1, 3), (2, 4), (3, 7) and (4, 8). The first column of X is for β₀", [
        ("Xᵀ times X", "A small 2 × 2 table.", .24),
        ("Invert it", "Swap, flip, divide.", .49),
        ("Build X⁺", "Two rows, four columns.", .74),
        ("Times y", "Out come β₀ and β₁.")], 34),
    "pseudoinverse-projection": ("The picture behind the formula, with three points (1, 1), (2, 3), (3, 2)", [
        ("A sheet of lines", "Every β is one place on it.", .24),
        ("Come closer", "Three tries, then the best one.", .49),
        ("Right angle", "No move on the sheet helps now.", .74),
        ("A shadow", "X X⁺ y is the prediction.")], 28),
    "pseudoinverse-twins": ("The general pseudoinverse also works where the formula with the inverse breaks down", [
        ("Twins", "Two equal columns, no inverse.", .24),
        ("Too many answers", "The whole orange line is best.", .49),
        ("Undo the stretch", "Divide where you can, keep 0.", .74),
        ("Take the shortest", "One clear answer again.")], 32),
    "maximum-likelihood": ("Orange shows how likely each point is under the bell curve", [
        ("Slide the bell", "Points far from the center are very unlikely.", .3),
        ("Add up the logs", "One badly explained point ruins the total.", .7),
        ("Best explanation", "The peak is exactly the mean of the data.")]),
    "ridge-lasso": ("The budget for the weights shrinks from left to right in time. The dot is the best fit inside it", [
        ("Large budget", "The answer is close to the best fit without a limit."),
        ("Shrink it", "Orange is the SSE curve that just touches the shape."),
        ("Circle or corner", "The diamond is touched at a corner, where one weight is exactly 0.")]),
    "perceptron": ("Only mistakes teach. Points on the right side change nothing", [
        ("Find a mistake", "The circled point is on the wrong side."),
        ("Turn the line", "Move the boundary a little toward getting it right."),
        ("Done", "It stops when no point is wrong.", 1)]),
    "logistic-regression": ("28 students. The curve is the predicted chance of passing", [
        ("A lazy start", "The curve is flat, so the model is unsure about everybody.", .15),
        ("Make it steeper", "Orange lines are mistakes. Confident ones cost most.", .5),
        ("Soft where it's mixed", "Around 4 hours some pass and some fail, so the curve stays soft.")]),
    "softmax-regression": ("Three classes, three scores, one probability for each", [
        ("Score every class", "Each class has its own linear score.", .15),
        ("Turn scores into shares", "At the star the three shares always add up to 1.", .5),
        ("Regions appear", "Each region belongs to the class with the largest share.")]),
    "confusion-matrix": ("100 cases, 40 of them really positive. Only the threshold moves", [
        ("Strict threshold", "Few alarms, nearly all right, but many cases are missed.", .4),
        ("Loose threshold", "Nothing is missed, but there are many false alarms.", .85),
        ("You decide", "The model gives scores. The threshold is a business decision.")]),
    "roc-auc": ("The curve collects every threshold in one picture", [
        ("Start strict", "At 1.0 nothing is called positive.", .3),
        ("Move left", "Going up is a real case found. Going right is a false alarm.", .75),
        ("Measure the area", "0.94: a random positive beats a random negative 94% of the time.")]),
    "precision-recall": ("Same model, same scores. Only the share of positives changes", [
        ("Half are positive", "Both curves look great.", .08),
        ("Positives get rare", "The false alarms now come from a huge pile of negatives.", .7),
        ("1 in 200", "The left curve never moved. The right one shows the problem.")]),
    "calibration": ("Dots on the diagonal mean that 80% really means 80%", [
        ("Too sure of itself", "When it says 95%, only about 80% are positive.", .25),
        ("Divide the scores", "A temperature above 1 pulls extreme scores to the middle.", .8),
        ("Honest numbers", "The ranking of the cases is still exactly the same.")]),
    "regression-metrics": ("One bad row, two ways to measure the damage", [
        ("All is well", "Both lines agree while the data is clean.", .15),
        ("One point runs away", "Its squared error grows much faster than its distance.", .65),
        ("Two answers", "The squared line is dragged along. The absolute one stays.")]),
    "k-nearest-neighbors": ("The lines from the star show whom it asks", [
        ("Ask one", "Every odd point gets its own island: overfitting.", .15),
        ("Ask a few more", "Single odd points are outvoted, and the border calms down.", .6),
        ("Ask nearly everybody", "Now places no longer matter, and the error rises again.")]),
    "curse-of-dimensionality": ("Distances from one random point to 1,000 others, divided by their average", [
        ("1 dimension", "Some points are very near, some very far.", .15),
        ("More dimensions", "The distances bunch together around the average.", .7),
        ("1,000 dimensions", "Nearest and farthest are almost the same.")]),
    "naive-bayes": ("An email is read word by word. The word frequencies are examples", [
        ("Start with the prior", "Before reading, 40% of all mail is spam.", .16),
        ("Each word pushes", "\"meeting\" is four times as common in normal mail, so belief drops.", .5),
        ("Add up the evidence", "After five words the model is 99% sure.")]),
    "linear-discriminant-analysis": ("The shadows of two classes on a turning line", [
        ("Cast shadows", "Every point drops straight onto the line."),
        ("Turn the line", "Along the long side of the cloud the classes mix completely.", .7),
        ("Best angle", "Means far apart and each class tight: the peak of the curve.")]),
    "svm-margin": ("All of these streets separate the classes. One is the widest", [
        ("A narrow street", "It separates the classes, but new points will fall on the wrong side.", .2),
        ("Turn it", "Two circled points always hold it up.", .65),
        ("The widest one", "The other points could move or vanish. Nothing would change.")]),
    "svm-soft-margin": ("Overlapping classes. Circled points are inside the street or across it", [
        ("Cheap violations", "A small C allows a wide street with many points on it.", .25),
        ("Raise the price", "The street narrows and fewer points stand on it.", .75),
        ("Expensive violations", "Now a handful of points decide everything.")]),
    "kernel-trick": ("The height of a point is its squared distance from the center", [
        ("Stuck in 2D", "No straight line separates the disc from the ring.", .12),
        ("Lift the points", "The ring rises higher than the disc.", .52),
        ("Cut with a plane", "Seen from above, the flat cut is a circle.")]),
    "svm-gamma": ("Circled points are support vectors. C stays at 1, only γ grows", [
        ("Too smooth", "Every point reaches far, so the border is nearly straight.", .3),
        ("Just right", "The border follows the two moons.", .65),
        ("Islands", "Each point only knows itself. The training error vanishes, the other one grows.")]),
    "information-gain": ("One question, tried at every possible position", [
        ("Slide the split", "Each side gets an entropy: 0 is pure, 1 is a perfect mix."),
        ("Draw the gain", "How much clearer did the question make things?", .75),
        ("Take the peak", "Both measures agree on the best question.")]),
    "decision-tree": ("Every new leaf cuts one box in two", [
        ("No question yet", "One box, one answer: half are wrong.", .1),
        ("Ask the best questions", "A few cuts already find the shape.", .55),
        ("Ask too many", "Tiny boxes around single points. Error on new data goes up again.")]),
    "bagging": ("60 trees, each trained on its own random draw of the same data", [
        ("Jumpy trees", "Each single tree also learns the noise of its own draw.", .15),
        ("Average them", "Their mistakes point in different directions and cancel out.", .5),
        ("A limit", "The trees still resemble each other, so the curve goes flat.")]),
    "random-forest": ("Strong color means the trees agree. Pale means they don't", [
        ("One tree", "Hard boxes and no doubt anywhere.", .1),
        ("Let more trees vote", "The votes soften the borders.", .6),
        ("200 trees", "More trees never hurt. They only stop helping.")]),
    "adaboost": ("The size of a point is its weight. Each round adds one straight cut", [
        ("First cut", "One simple rule gets 87% right.", .06),
        ("Mistakes grow", "Points it got wrong become heavier and attract the next cut.", .55),
        ("Weighted vote", "Together, 18 simple cuts make a staircase with no mistakes.")]),
    "gradient-boosting": ("Left is the model so far. Right is what it still gets wrong", [
        ("Start with the average", "Everything is left over.", .04),
        ("Fit the leftovers", "A small tree predicts the residuals. 30% of it is added to the model.", .4),
        ("Repeat", "Each round has less to fix, until only noise is left.")]),
    "early-stopping": ("The same training, seen by the training data and by new data", [
        ("Learn the shape", "Both errors fall. The first trees find the real pattern.", .38),
        ("Stop here", "The validation error reaches its lowest point.", .49),
        ("Learn the noise", "The training error goes on falling, but new data gets worse.")]),
    "xgboost": ("Three steps on one leaf, to show the idea. The real algorithm takes one step per tree", [
        ("Lay a parabola", "It matches the loss in height, slope and bend.", .13),
        ("Jump to its bottom", "One jump covers most of the way.", .45),
        ("Again", "Using only the slope is far slower: see the orange line.")]),
    "permutation-importance": ("One column at a time is shuffled, and the model has to predict with it", [
        ("Shuffle income", "The model loses a third of its accuracy: it needs this.", .25),
        ("Shuffle the others", "Age matters a little, debt clearly.", .75),
        ("Shuffle shoe size", "Almost nothing happens, so it wasn't used.")]),
    "k-means": ("Three badly placed centers find three groups", [
        ("Assign", "Every point joins its nearest center.", .08),
        ("Move, then repeat", "Each center walks to the middle of its points.", .7),
        ("Nothing changes", "When no point switches sides, it's finished.")]),
    "choosing-k": ("The lines are the distances to the nearest center", [
        ("Too few", "Long lines: one center serves several groups.", .37),
        ("Four", "The bend on the left and the peak on the right agree.", .5),
        ("Too many", "Lines still get shorter, but real groups are cut apart.")]),
    "hierarchical-clustering": ("Every merge on the left draws one bracket on the right", [
        ("All alone", "15 points are 15 groups.", .06),
        ("Join the closest two", "The height of the bracket is their distance.", .8),
        ("Cut where it's long", "The two tall brackets say: there are three real groups.")]),
    "dbscan": ("No number of groups was given, only a radius and a minimum crowd", [
        ("Start in a crowd", "A point with at least 5 points in reach starts a group.", .1),
        ("Spread", "Everyone in reach joins and passes it on.", .92),
        ("Leftovers are noise", "Nobody reached the gray points.")]),
    "gaussian-mixture": ("Colors are mixed by how much a point belongs to each bell", [
        ("A bad guess", "Both bells cover everything.", .08),
        ("Share, then refit", "Points are shared out, and each bell moves to its shares.", .45),
        ("Settled", "Points in between keep belonging to both.")]),
    "isolation-forest": ("Random cuts until the white point is alone in its box", [
        ("Cut at random", "A random feature, a random position.", .2),
        ("The outlier is alone", "It takes 3 cuts on the left.", .35),
        ("The ordinary point isn't", "In the crowd it takes 13.")]),
    "pca": ("Both curves always add up to the same total: what the line doesn't keep, it loses", [
        ("Cast shadows", "Orange points are the shadows of the blue ones."),
        ("Turn the line", "Wide shadows come with short green lines.", .7),
        ("The best angle", "Most spread and least distance: the same line.")]),
    "svd-digits": ("Each picture is the average plus a few patterns, each with its own amount", [
        ("Only the average", "With 0 patterns all digits look the same.", .08),
        ("Add patterns", "With 12 numbers instead of 64 you can read them.", .5),
        ("The rest is detail", "The last 40 patterns add almost nothing.")]),
    "t-sne": ("420 handwritten digits. The algorithm never sees which digit is which", [
        ("Start in a heap", "Every digit has 64 pixel values, squeezed into 2D at random.", .06),
        ("Pull and push", "Similar ones attract each other, all others push away.", .35),
        ("Islands", "Equal digits ended up together, without any labels.")]),
    # number by number (byhand.py)
    "likelihood-by-hand": ("Four values: 2, 3, 5, 6. The bell moves to the mean, then takes the right width", [
        ("Score a guess", "Height of the bell at each value, then its logarithm. Add them up.", .51),
        ("Move the center", "The mean of x − μ says which way. At μ = 4 it is 0.", .86),
        ("Set the width", "The mean of the squares is 2.50. The sum of the logs is now highest.")], 24),
    "penalty-by-hand": ("The four points of the linear regression chapter, and a penalty that grows from 0 to 20", [
        ("No penalty", "Both give 9 / 5 = 1.80, like plain linear regression.", .24),
        ("Raise the price", "Ridge divides by more. Lasso subtracts more.", .85),
        ("Exactly zero", "From λ = 18 on nothing is left for lasso. Ridge never gets there.")], 24),
    "perceptron-by-hand": ("Four points and every update until no mistake is left. The learning rate is 1", [
        ("Score all points", "y · score is positive if the answer is right.", .27),
        ("Fix one mistake", "Add y times (1, x₁, x₂) to β.", .46),
        ("Repeat", "Other points may flip. Go on until all four are positive.")], 24),
    "logistic-by-hand": ("Five students and every number of the fit, rounded. The steps shown jump ahead at the end", [
        ("Predict and score", "The S-curve turns a score into p. Confident mistakes cost most.", .3),
        ("Find the slopes", "Average y − p, once plain and once times x.", .56),
        ("Move, repeat", "The curve gets steeper. It stops where the mean of y − p is 0.")], 24),
    "softmax-by-hand": ("One example of class 2. To keep it short, the steps move the scores themselves, not the weights", [
        ("Scores to shares", "Raise e to each score, then divide by the sum.", .27),
        ("Compare", "Slope = share − truth. The three slopes add up to 0.", .56),
        ("Step, repeat", "Class 2 rises, the others fall. The steps get smaller.")], 24),
    "constant-by-hand": ("Five values, one of them far away: 1, 2, 3, 4, 10. Which single guess is best?", [
        ("Measure one guess", "Squares and sizes of the misses, and who lies above.", .5),
        ("Slide the guess", "At 3 the votes cancel: smallest absolute error.", .73),
        ("Go on", "At 4 the misses cancel: smallest squared error. Then both rise.")], 24),
    "counting-by-hand": ("Training is counting: 8 words from spam, 8 from normal mail. The counts are examples", [
        ("Count", "\"meeting\" never occurred in spam. A plain 0 would decide alone.", .24),
        ("Add 1", "Every count gets one extra, so the total is 8 + 3 = 11.", .42),
        ("Judge an email", "Start with 40% spam and multiply word by word.")], 24),
    "direction-by-hand": ("Two classes, four points each. The first feature is noisy, the second is not", [
        ("Cast shadows", "J compares the gap of the means with the width of the classes.", .36),
        ("Try directions", "From mean to mean gives only 3.20: too much noise.", .87),
        ("Use the formula", "(0.5, 2) leans away from the noisy feature: 5.00.")], 24),
    "street-by-hand": ("Six points and four streets. An arrow marks the points that touch the street", [
        ("Measure a street", "β is scaled so that the nearest points give exactly 1.", .41),
        ("Turn it", "The shorter β is, the wider the street.", .81),
        ("The widest", "Only two points push. They alone build β.")], 24),
    "split-by-hand": ("Eight examples, four of each class. Every split gets one row", [
        ("Measure one split", "Count both sides, take their entropies, and average them.", .41),
        ("Try the others", "The green curve collects the gains.", .92),
        ("Take the best", "The first of the best rows wins.")], 24),
    "adaboost-by-hand": ("Six examples, three rounds. No single stump can get all of them right", [
        ("Weigh the mistakes", "Add up the weights of the wrong ones. That gives the voice.", .35),
        ("Change the weights", "Wrong ones grow, right ones shrink. The sum is 1 again.", .55),
        ("Next rounds", "The next stump looks at the heavy points first.")], 24),
    "boosting-by-hand": ("Five points. Each tree has one question, and half of its answer is added", [
        ("What is left?", "Start with the mean, 5. The residuals show what is missing.", .28),
        ("Fit a small tree", "Each leaf answers with the mean of its residuals.", .58),
        ("Add half, repeat", "The staircase climbs to the points and the loss falls.")], 24),
    "xgboost-by-hand": ("Six examples with log loss, first tree. The leaf values are changes of the score", [
        ("Add up g and q", "Slopes and bends on each side give gain and leaf values.", .41),
        ("Try the others", "Same arithmetic, one row for each split.", .92),
        ("Take the best", "Its left leaf lowers the score, its right leaf raises it.")], 24),
    "k-means-by-hand": ("Six points and two centers that start badly: both in the same group", [
        ("Measure, pick", "Squared distance to A and B. The smaller one wins.", .36),
        ("Move", "Each center goes to the mean of its own points.", .5),
        ("Repeat", "Points change sides, inertia falls, until nothing moves.")], 24),
    "em-by-hand": ("Six values and two bells that start in the wrong places. Shares instead of hard choices", [
        ("Share the points", "A's height divided by both heights: that is A's share.", .31),
        ("Refit the bells", "New center = sum of share · x, divided by the sum of shares.", .55),
        ("Repeat", "The shares move toward 0 and 1, and the bells get narrow.")], 24),
    "pca-by-hand": ("Four points. Multiplying by Σ again and again turns any start toward the widest direction", [
        ("Measure a direction", "Shadows, then the mean of their squares: the variance.", .3),
        ("Let Σ turn it", "Multiply v by Σ and shrink it back to length 1.", .59),
        ("Until it rests", "The variance climbs from 3 to 4, the largest there is.")], 24),
    # side by side (compare.py)
    "compare-regression": ("40 rows. Useless features are added, and three models have to cope. Typical result of 60 repeats", [
        ("5 good features", "All three find the true weights (white).", .114),
        ("Useless ones join", "Orange gives them weight anyway. Green sets most to 0.", .745),
        ("Nearly as many as rows", "Without a penalty the weights explode.")], 14),
    "compare-classification": ("Six models learn the same 180 points. The errors are measured on 8,000 new ones", [
        ("Probabilities or not", "The perceptron stops anywhere. Logistic regression settles in the middle.", .314),
        ("Describe each class", "Naive Bayes ignores the tilt, LDA uses it. On the ring it is the other way around.", .643),
        ("The street", "Straight it fails on the ring. With a kernel it can do both.")], 18),
    "compare-both": ("Left numbers, in the middle classes. The settings of each model were chosen by cross-validation", [
        ("Look or ask", "k-NN averages neighbors. A single tree makes coarse steps.", .314),
        ("Average or correct", "The forest averages many trees, AdaBoost weighs mistakes.", .643),
        ("Follow the slope", "Gradient boosting and XGBoost add small corrections.")], 18),
    "compare-clustering": ("Colors are the groups that were found, gray is noise. Three data sets with known groups", [
        ("Centers and merges", "Both want round groups. Stretched ones and moons get cut.", .475),
        ("Density", "DBSCAN follows any shape, if one radius fits.", .72),
        ("Bells", "The mixture can stretch, but it can't bend.")], 16),
    "compare-anomalies": ("Orange points are the strange ones. Rings: the 10 that each method finds strangest", [
        ("Random cuts", "Fine around a crowd. The hole in the ring is hard to see.", .322),
        ("Lonely points", "Far from its neighbors is far, inside or outside.", .66),
        ("Low density", "Eight bells can follow the ring. One bell couldn't.")], 15),
    "compare-reduction": ("360 digits with 64 pixels each, twice in 2D. t-SNE starts from the map of PCA", [
        ("The same start", "PCA is done at once. Its groups overlap.", .05),
        ("Friends move together", "t-SNE keeps far more of the true neighbors.", .5),
        ("The price", "The order of the large distances gets worse than in PCA.")], 12),
}  # fmt: skip
