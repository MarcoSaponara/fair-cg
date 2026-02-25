# Load the dataset
data_mannwhitney <- read.csv("~/Desktop/repo/srctables/data/data_mannwhitney.csv")

data_mannwhitney$avg_end_round <- as.numeric(data_mannwhitney$avg_end_round)
data_mannwhitney$fair <- factor(data_mannwhitney$fair, levels = c(1, 0))

# "two.sided" (default): the two groups differ in location (either direction).
# "greater": the first group tends to have larger values than the second.
# "less": the first group tends to have smaller values than the second.

# With the formula interface, the first group is the first level of x 
# (in the factor level order).
# If x is numeric 0/1, its levels are ordered "0", then "1". 
# alternative = "greater" tests: y∣x=0 > y∣x=1
# alternative = "less" tests: y∣x=0 < y∣x=1
wilcox.test(avg_end_round ~ fair, 
            data=data_mannwhitney, 
            alternative='greater', 
            conf.int = TRUE # 95% CI for the Hodges–Lehmann shift (y|1 minus y|0)
            ) 

n1 <- sum(data_mannwhitney$fair == 1)
n0 <- sum(data_mannwhitney$fair == 0)

