from typing import Optional

from pydantic import BaseModel,EmailStr,Field

class Student(BaseModel):
    name:str='vishal'
    age:Optional[int]=None
    email:EmailStr
    cgpa: float = Field(gt=0,lt=10)

new_student = {'age':22,'email':'abc@gmail.com','cgpa':8}

student = Student(**new_student)

print(student)