%install BBOB
gitclone('https://github.com/numbbo/coco-experiment.git');
system('python coco-experiment/scripts/fabricate');
run("coco-experiment/build/matlab/setup.m");