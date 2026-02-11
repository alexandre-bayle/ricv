#!/bin/bash

sample_sizes=(100000 10000 1000 100)
# sample_sizes=(100000 30000 10000 1000 100) # if you want to include the sample size 30000 used in experiments with ST fully dense beta


method=$1
n_reps=$2
path_to_res=$3
dense_beta=$4
fig1=$5

path=$path_to_res"/"
[ ! -d $path ] && mkdir $path

for n in ${sample_sizes[@]}
do
    k=10
    echo -e "Sample size: "$n", number of folds: "$k
    for i in $(seq 1 $n_reps)
    do
		if [ ! -f $path$method"_opti/n_"$n"/rep_"$i".h5" ] # this line is useful to check if running the Python script worked in a previous run for the replication i
		then
			echo -e "Running replication "$i" in this run"
			echo -e "Sample size is "$n", number of folds is "$k", index of the replication is  "$i"...\n"
			python cv_num_exper.py $method $n $k $i $path_to_res $dense_beta $fig1
		else
			echo -e "Replication "$i" already worked in a previous run"
		fi
    done
done
