from turtle import *         #importing the turtle graphics module
from random import randint   #importing the randint from ramdom module

speed(0)                     #the speed of turtle can be adjusted here

bgcolor('black')             #black as the background colour

x = 1

while x<400:

    r = randint(0,255)
    g = randint(0,255)
    b = randint(0,255)         #randint(start,stop+1)

    colormode(255)             #this function is used to return the color mode.

    pencolor(b,r,g)            #setting the color triples in brg pattern 

    fd(80+x)                   #turtle moves forward 80+x steps and 90.911 degree right
    rt(90.911)

    x=x+1                      #repeats the process by incrementing the value of x by one.

exitonclick()                  #exits the program
