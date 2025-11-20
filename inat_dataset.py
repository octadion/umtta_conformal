import os
import json
from PIL import Image
from torch.utils.data import Dataset

class iNaturalistDataset(Dataset):
    def __init__(self, root_dir, json_file, transform=None):
        """
        """
        self.root_dir = root_dir
        self.transform = transform
        
        with open(json_file, 'r') as f:
            data = json.load(f)

        self.categories = {cat['id']: idx for idx, cat in enumerate(data['categories'])}
        self.num_classes = len(self.categories)
        
        self.images = []
        self.labels = []
        
        for cat_id in self.categories.keys():
            cat_dir = os.path.join(root_dir, str(cat_id))
            if not os.path.exists(cat_dir):
                continue
            
            for img_name in os.listdir(cat_dir):
                if img_name.endswith('.jpg'):
                    img_path = os.path.join(cat_dir, img_name)
                    self.images.append(img_path)
                    self.labels.append(self.categories[cat_id])
        
        print(f"Loaded {len(self.images)} images from {len(self.categories)} categories")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label