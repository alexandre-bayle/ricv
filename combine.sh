#!/bin/bash

sample_sizes=(100000 10000 1000 100)
# sample_sizes=(100000 30000 10000 1000 100) # if you want to include the sample size 30000 used in experiments with ST fully dense beta

method=$1
n_reps=$2
path_to_res=$3

algos=($method"_opti" $method"x1")

path=$path_to_res"/"


for algo in ${algos[@]}
do
    echo -e $algo
    path=$path_to_res"/"$algo
    for n in ${sample_sizes[@]}
    do
		echo -e $n
		path2=$path
		path2+="/n_"$n
		if [ ! -f $path2"/all_reps.h5" ]
		then
			echo -e "Combining "$n_reps" reps for algo = "$algo", n = "$n"...\n"
			python combine_results.py $algo $n $n_reps $path_to_res
		else
			echo -e "Combining for n="$n" already done in a previous run"
		fi
    done
done

for algo in ${algos[@]}
do
    if [[ $algo = ${algos[0]} ]]
    then
        for algo2 in ${algos[@]}
        do
            if ! [[ $algo2 = $algo ]]
            then
                comp=$algo"_"$algo2
                echo -e $comp
                path=$path_to_res"/"$comp
				for n in ${sample_sizes[@]}
				do
					echo -e $n
					path2=$path
					path2+="/n_"$n
					if [ ! -f $path2"/all_reps.h5" ]
					then
						echo -e "Combining "$n_reps" reps for comp = "$comp", n = "$n"...\n"
						python combine_results.py $comp $n $n_reps $path_to_res
					else
						echo -e "Combining for n="$n" already done in a previous run"
					fi
				done
            fi
        done
    fi
done
