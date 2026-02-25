# Data Import and Preparation
fair_rational <- read.csv("~/Desktop/repo/srctables/data/fair-end-rational.csv")  
fair_nonrational <- read.csv("~/Desktop/repo/srctables/data/fair-end-nonrational.csv") 
zero_rational <- read.csv("~/Desktop/repo/srctables/data/zero-end-rational.csv")  
zero_nonrational <- read.csv("~/Desktop/repo/srctables/data/zero-end-nonrational.csv")


fair_rational$score <-as.numeric(fair_rational$score)
fair_nonrational$score <-as.numeric(fair_nonrational$score)

zero_rational$score <-as.numeric(zero_rational$score)
zero_nonrational$score <-as.numeric(zero_nonrational$score)

# Wilcoxon–Mann–Whitney (rank-sum) test
fair_res <- wilcox.test(fair_rational$score,
                       fair_nonrational$score,
                       alternative = "less",  # "two.sided"/"greater"/"less"
                       conf.int = TRUE) # optional: Hodges–Lehmann CI for location shift

print(fair_res)

zero_res <- wilcox.test(zero_rational$score,
                        zero_nonrational$score,
                        alternative = "less",  # "two.sided"/"greater"/"less"
                        conf.int = TRUE) # optional: Hodges–Lehmann CI for location shift

print(zero_res)
