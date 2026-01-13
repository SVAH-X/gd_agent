# env_vision.py (pseudocode structure)
class GeometryDashVisionEnv:
    def step(self, action):
        # Action: simulate key presses.
        
        # State: OCR-based, no memory reads.
        # image = dxcam.grab()
        # percent, is_dead = self.ocr_model.predict(image) 
        
        # Audio: use WASAPI (reusable).
        
        # Output dict.
        obs = {
            "image": image,
            "audio": audio,
            "state_vec": np.zeros(2)  # Vision mode lacks precise coords; use zeros or estimates.
        }
        
        info = {
            "percent": percent_from_ocr,
            "mode": "vision"  # Source tag.
        }
        return obs, reward, done, info
    
    
    
    
