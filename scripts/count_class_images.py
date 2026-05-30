import os
p = os.path.join('data','plant_village','PlantVillage')
if not os.path.exists(p):
    p = os.path.join('data','PlantVillage')
print('class,count')
for d in sorted(os.listdir(p)):
    dpath = os.path.join(p,d)
    if os.path.isdir(dpath):
        cnt = 0
        for root, dirs, files in os.walk(dpath):
            for f in files:
                if f.lower().endswith(('.jpg','.jpeg','.png')):
                    cnt += 1
        print(f"{d},{cnt}")
