# Origin Medical Submission Checklist

## ✅ Code Requirements
- [ ] `Trainer.py` - Training script ready
- [ ] `Tester.py` - Testing script ready
- [ ] `models.py` - All architectures implemented
- [ ] Helper utilities (data loading, augmentation, visualization)
- [ ] requirements.txt with all dependencies
- [ ] Code follows PEP-8 guidelines

## ✅ Model Requirements
- [ ] At least 3 different hypotheses trained
- [ ] All model weights saved as `.pth` files
- [ ] Model naming: `hypothesis_1_full_saved_model.pth`, etc.
- [ ] Final best model: `hypothesis_final_full_saved_model.pth`

## ✅ Documentation Requirements
- [ ] README.md with setup and usage instructions
- [ ] Report.pdf with methodology and experiments
- [ ] Report includes:
  - [ ] Overall approach and thought process
  - [ ] Data preprocessing rationale
  - [ ] At least 3 model experiments documented
  - [ ] Future improvement suggestions
  - [ ] Key takeaways

## ✅ Folder Structure (CRITICAL)
```
Firstname_Lastname_team/
├── task_1_landmark/
│   ├── Model Weights/
│   │   ├── hypothesis_1_full_saved_model.pth
│   │   ├── hypothesis_2_full_saved_model.pth
│   │   ├── hypothesis_3_full_saved_model.pth
│   │   └── hypothesis_final_full_saved_model.pth
│   ├── Python Script/
│   │   ├── Trainer.py (or .ipynb)
│   │   ├── Tester.py (or .ipynb)
│   │   └── Assets/ (optional utilities)
│   ├── Report/
│   │   └── Report.pdf
│   └── ReadMe.md
```

## ✅ Before Pushing to GitHub
- [ ] .gitignore created (exclude datasets, large files)
- [ ] README is comprehensive
- [ ] All code has proper comments
- [ ] Remove any API keys or sensitive data

## ✅ Final Submission to Origin Medical
- [ ] Create zip file: `Firstname_Lastname_team.zip`
- [ ] Email to: careers@originmedical.ai
- [ ] Subject: "Research Team Role Challenge Submission"
- [ ] Body includes:
  - [ ] Brief introduction
  - [ ] GitHub repository link
  - [ ] Any special instructions
- [ ] Check deadline: [from email]

## 🚨 Critical Points
- Both Part A (landmark) AND Part B (segmentation) must be completed for evaluation
- Plagiarism check will be performed
- Code must be properly formatted (PEP-8)
- Test set predictions should be on separate/unseen images
