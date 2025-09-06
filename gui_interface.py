"""
Simple GUI interface for plant disease detection
"""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
import os
from plant_disease_model import PlantDiseaseModel

class PlantDiseaseGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Plant Disease Detection System")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f0f0')
        
        # Initialize model
        self.model = PlantDiseaseModel()
        self.model_loaded = False
        
        # Current image path
        self.current_image_path = None
        
        self.setup_ui()
        self.load_model()
    
    def setup_ui(self):
        """Setup the user interface"""
        # Title
        title_label = tk.Label(
            self.root, 
            text="🌱 Plant Disease Detection System 🌱",
            font=("Arial", 20, "bold"),
            bg='#f0f0f0',
            fg='#2e7d32'
        )
        title_label.pack(pady=20)
        
        # Model status frame
        status_frame = tk.Frame(self.root, bg='#f0f0f0')
        status_frame.pack(pady=10)
        
        self.status_label = tk.Label(
            status_frame,
            text="Model Status: Loading...",
            font=("Arial", 12),
            bg='#f0f0f0',
            fg='#d32f2f'
        )
        self.status_label.pack()
        
        # Button frame
        button_frame = tk.Frame(self.root, bg='#f0f0f0')
        button_frame.pack(pady=20)
        
        # Load image button
        self.load_btn = tk.Button(
            button_frame,
            text="📁 Select Image",
            font=("Arial", 14, "bold"),
            bg='#4caf50',
            fg='white',
            padx=20,
            pady=10,
            command=self.load_image,
            cursor="hand2"
        )
        self.load_btn.pack(side=tk.LEFT, padx=10)
        
        # Predict button
        self.predict_btn = tk.Button(
            button_frame,
            text="🔍 Analyze Plant",
            font=("Arial", 14, "bold"),
            bg='#2196f3',
            fg='white',
            padx=20,
            pady=10,
            command=self.predict_image,
            state=tk.DISABLED,
            cursor="hand2"
        )
        self.predict_btn.pack(side=tk.LEFT, padx=10)
        
        # Image display frame
        image_frame = tk.Frame(self.root, bg='#f0f0f0')
        image_frame.pack(pady=20, expand=True, fill=tk.BOTH)
        
        # Image label
        self.image_label = tk.Label(
            image_frame,
            text="No image selected\n\nClick 'Select Image' to upload a plant image",
            font=("Arial", 14),
            bg='#e8f5e8',
            fg='#666666',
            relief=tk.SUNKEN,
            borderwidth=2
        )
        self.image_label.pack(pady=20, padx=20, expand=True, fill=tk.BOTH)
        
        # Results frame
        results_frame = tk.Frame(self.root, bg='#f0f0f0')
        results_frame.pack(pady=20, fill=tk.X, padx=20)
        
        # Results label
        self.results_label = tk.Label(
            results_frame,
            text="Results will appear here after analysis",
            font=("Arial", 14),
            bg='#f5f5f5',
            fg='#333333',
            relief=tk.RIDGE,
            borderwidth=2,
            pady=15
        )
        self.results_label.pack(fill=tk.X)
        
        # Progress bar
        self.progress = ttk.Progressbar(
            self.root,
            mode='indeterminate',
            length=400
        )
        
        # Instructions
        instructions = tk.Label(
            self.root,
            text="💡 Tip: For best results, use clear images of individual plant leaves",
            font=("Arial", 10, "italic"),
            bg='#f0f0f0',
            fg='#666666'
        )
        instructions.pack(pady=10)
    
    def load_model(self):
        """Load the trained model"""
        try:
            # Check if model file exists
            model_path = 'trained_plant_disease_model.h5'
            if not os.path.exists(model_path):
                model_path = 'best_plant_disease_model.h5'
            
            if not os.path.exists(model_path):
                self.status_label.config(
                    text="⚠️ Model not found! Please train the model first.",
                    fg='#d32f2f'
                )
                messagebox.showwarning(
                    "Model Not Found",
                    "No trained model found. Please run 'train_model.py' first to train the model."
                )
                return
            
            self.model.load_model(model_path)
            self.model_loaded = True
            self.status_label.config(
                text="✅ Model loaded successfully!",
                fg='#2e7d32'
            )
            
        except Exception as e:
            self.status_label.config(
                text=f"❌ Error loading model: {str(e)}",
                fg='#d32f2f'
            )
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
    
    def load_image(self):
        """Load and display an image"""
        file_types = [
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
            ("All files", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title="Select Plant Image",
            filetypes=file_types
        )
        
        if file_path:
            try:
                # Load and display image
                self.current_image_path = file_path
                self.display_image(file_path)
                
                # Enable predict button
                if self.model_loaded:
                    self.predict_btn.config(state=tk.NORMAL)
                
                # Clear previous results
                self.results_label.config(
                    text="Image loaded successfully! Click 'Analyze Plant' to detect diseases.",
                    bg='#e3f2fd',
                    fg='#1565c0'
                )
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")
    
    def display_image(self, image_path):
        """Display image in the GUI"""
        try:
            # Open and resize image
            image = Image.open(image_path)
            
            # Calculate display size (maintain aspect ratio)
            display_size = (400, 300)
            image.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(image)
            
            # Update label
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # Keep a reference
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image: {str(e)}")
    
    def predict_image(self):
        """Predict disease in the loaded image"""
        if not self.current_image_path:
            messagebox.showwarning("No Image", "Please select an image first.")
            return
        
        if not self.model_loaded:
            messagebox.showerror("Model Error", "Model not loaded. Please check the model file.")
            return
        
        try:
            # Show progress
            self.progress.pack(pady=10)
            self.progress.start()
            self.root.update()
            
            # Make prediction
            prediction, confidence = self.model.predict_with_confidence(
                self.current_image_path,
                confidence_threshold=0.6
            )
            
            # Stop progress
            self.progress.stop()
            self.progress.pack_forget()
            
            # Display results
            self.display_results(prediction, confidence)
            
        except Exception as e:
            self.progress.stop()
            self.progress.pack_forget()
            messagebox.showerror("Prediction Error", f"Failed to analyze image: {str(e)}")
    
    def display_results(self, prediction, confidence):
        """Display prediction results"""
        if prediction == "Uncertain":
            result_text = f"🤔 Uncertain Prediction\n\nConfidence: {confidence:.1%}\n\n"
            result_text += "The model is not confident about this prediction.\n"
            result_text += "Please try with a clearer image or consult an expert."
            bg_color = '#fff3e0'
            fg_color = '#ef6c00'
        elif prediction == "Healthy":
            result_text = f"✅ Plant appears HEALTHY!\n\nConfidence: {confidence:.1%}\n\n"
            result_text += "No signs of disease detected. Your plant looks good!"
            bg_color = '#e8f5e8'
            fg_color = '#2e7d32'
        else:  # Diseased
            result_text = f"⚠️ Disease DETECTED!\n\nConfidence: {confidence:.1%}\n\n"
            result_text += "The plant shows signs of disease. Consider consulting\n"
            result_text += "an agricultural expert for proper treatment."
            bg_color = '#ffebee'
            fg_color = '#c62828'
        
        self.results_label.config(
            text=result_text,
            bg=bg_color,
            fg=fg_color,
            font=("Arial", 12, "bold")
        )
    
    def run(self):
        """Start the GUI application"""
        self.root.mainloop()

def main():
    """Main function to run the GUI"""
    root = tk.Tk()
    app = PlantDiseaseGUI(root)
    app.run()

if __name__ == "__main__":
    main()
