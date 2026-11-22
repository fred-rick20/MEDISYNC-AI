import os
import requests
from PIL import Image
from io import BytesIO

def download_image(url, filename, size=(800, 400)):
    try:
        response = requests.get(url)
        if response.status_code == 200:
            img = Image.open(BytesIO(response.content))
            img = img.resize(size, Image.Resampling.LANCZOS)
            img.save(filename)
            print(f"Downloaded and saved {filename}")
        else:
            print(f"Failed to download {url}")
    except Exception as e:
        print(f"Error processing {url}: {str(e)}")

def main():
    # Create directories if they don't exist og", exist_ok=True)
    os.makedirs("MEDISYNC-AI-main/static/assets/blog/authors", exist_ok=True)

    # Blog post images
    blog_images = {
        "featured.jpg": "https://images.unsplash.com/photo-1576091160550-2173dba999ef?w=800&h=400&fit=crop",
        "immune.jpg": "https://images.unsplash.com/photo-1571019613454-1cb2f99b2d8b?w=800&h=400&fit=crop", 
        "mental.jpg": "https://images.unsplash.com/photo-1506126613408-eca07ce68773?w=800&h=400&fit=crop",
        "nutrition.jpg": "https://images.unsplash.com/photo-1490645935967-10de6ba17061?w=800&h=400&fit=crop"
    }

    # Author images
    author_images = {
        "dr-sarah-johnson.jpg": "https://images.unsplash.com/photo-1559839734-2b71ea197ec2?w=200&h=200&fit=crop",
        "dr-michael-chen.jpg": "https://images.unsplash.com/photo-1622253692010-333f2da6031d?w=200&h=200&fit=crop",
        "dr-emily-brown.jpg": "https://images.unsplash.com/photo-1594824476967-48c8b964273f?w=200&h=200&fit=crop",
        "dr-lisa-wang.jpg": "https://images.unsplash.com/photo-1594824476967-48c8b964273f?w=200&h=200&fit=crop"
    }

    # Download blog post images
    for filename, url in blog_images.items():
        filepath = os.path.join("MEDISYNC-AI-main/static/assets/blog", filename)
        download_image(url, filepath)

    # Download author images
    for filename, url in author_images.items():
        filepath = os.path.join("MEDISYNC-AI-main/static/assets/blog/authors", filename)
        download_image(url, filepath, size=(200, 200))

if __name__ == "__main__":
    main() 