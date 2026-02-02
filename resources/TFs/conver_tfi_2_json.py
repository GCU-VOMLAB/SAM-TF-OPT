import xml.etree.ElementTree as ET
import json

def main():
    def convert_tfi_to_json(tfi_path, reference_json_path, output_path):
        # 1. Load Reference JSON Structure (for shading/metadata)
        with open(reference_json_path, 'r') as f:
            ref_data = json.load(f)

        # 2. Parse TFI XML
        tree = ET.parse(tfi_path)
        root = tree.getroot()

        # 3. Extract and Normalize Data
        # Target format: [intensity, r, g, b, a] (all normalized 0-1)
        global_points = []
        
        # Namespace handling might be needed depending on exact XML structure, 
        # but based on provided file, simple tag search works.
        keys = root.findall(".//key[@type='TransFuncMappingKey']")
        
        for key in keys:
            # Intensity is already 0-1 float in TFI
            intensity = float(key.find('intensity').get('value'))
            
            # Color is 0-255 int in TFI -> Needs Normalization
            color_node = key.find('colorL')
            r = int(color_node.get('r')) / 255.0
            g = int(color_node.get('g')) / 255.0
            b = int(color_node.get('b')) / 255.0
            a = int(color_node.get('a')) / 255.0  # Alpha is also normalized
            
            global_points.append([intensity, r, g, b, a])

        # 4. Critical Step: Sort by Intensity
        # Transfer functions must be monotonic in X (intensity)
        global_points.sort(key=lambda x: x[0])

        # 5. Construct Final JSON
        final_json = {
            "global": global_points,
            "shading": ref_data.get("shading", {
                "enabled": False, 
                "ambient": 0.4, 
                "diffuse": 0.6, 
                "specular": 0.2
            }),
            "metadata": ref_data.get("metadata", {"version": "3.0"})
        }

        # 6. Save File
        with open(output_path, 'w') as f:
            json.dump(final_json, f, indent=2)

    # Execution
    convert_tfi_to_json('CARDIX_initial.tfi', 'calix.json', 'CARDIX.json')


if __name__ == "__main__":
    main()